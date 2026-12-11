"""Container services for tests, run by the Dagger CLI.

The Dagger CLI provisions an engine when none is running. Inside a Dagger
exec with nested access it joins the parent session instead, so the same
fixtures work on a developer machine and inside `dagger check`.
"""

import os
import shlex
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

import pytest


def find_free_port() -> int:
    """Find a free TCP port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def service_image(name: str, config_path: Path) -> str:
    """The image of service `name`.

    `METAXY_TEST_<NAME>_IMAGE` selects it when set, otherwise the image pinned in
    `.dagger/src/metaxy_ci/images/<name>/Dockerfile` next to `config_path` (tests.toml).
    """
    image = os.environ.get(f"METAXY_TEST_{name.upper()}_IMAGE")
    if image:
        return image
    dockerfile = config_path.parent / ".dagger" / "src" / "metaxy_ci" / "images" / name / "Dockerfile"
    return next(line.split()[1] for line in dockerfile.read_text().splitlines() if line.startswith("FROM "))


def service_pipeline(
    image: str,
    ports: Sequence[int],
    *,
    env: Mapping[str, str] | None = None,
    args: Sequence[str] = (),
    bindings: Mapping[str, str] | None = None,
) -> str:
    """A Dagger shell pipeline that runs `image` as a service with `ports` exposed.

    `args` replaces the image's command; the entrypoint still runs.
    `bindings` maps a hostname to the pipeline of another service, which this service reaches under that hostname.
    """
    service_args = f" --use-entrypoint --args {shlex.quote(','.join(args))}" if args else ""
    return " | ".join(
        [
            f"container | from {image}",
            *(f"with-env-variable {name} {shlex.quote(value)}" for name, value in (env or {}).items()),
            *(f"with-service-binding {alias} $({service})" for alias, service in (bindings or {}).items()),
            *(f"with-exposed-port {port}" for port in ports),
            f"as-service{service_args}",
        ]
    )


@contextmanager
def dagger_service(
    image: str,
    ports: Sequence[int],
    *,
    env: Mapping[str, str] | None = None,
    args: Sequence[str] = (),
    timeout: float = 300,
) -> Generator[dict[int, int]]:
    """Run `image` as a Dagger service and yield a map from each of its `ports` to a forwarded localhost port.

    `args` replaces the image's command; the entrypoint still runs.
    Skips the test when the Dagger CLI is not installed.
    """
    with _up(service_pipeline(image, ports, env=env, args=args), ports, timeout) as local_ports:
        yield local_ports


@contextmanager
def dagger_services(
    services: Mapping[str, tuple[str, Sequence[int]]],
    *,
    forwarder_image: str,
    timeout: float = 300,
) -> Generator[dict[str, dict[int, int]]]:
    """Run several Dagger services in one session and yield, for each, a map from its ports to localhost ports.

    `services` maps a hostname to the pipeline of a service (see `service_pipeline`) and the ports to forward.
    The services run in one Dagger session, so a pipeline can bind another service by its pipeline and reach the
    same instance. A socat container in `forwarder_image` forwards all the ports to the test process.
    Skips the test when the Dagger CLI is not installed.
    """
    targets = [(name, port) for name, (_, ports) in services.items() for port in ports]
    # The forwarder listens on one port per target, so services may expose the same port numbers.
    listen_ports = list(range(10000, 10000 + len(targets)))
    script = "\n".join(
        [
            *(
                f"socat TCP-LISTEN:{listen},fork,reuseaddr TCP:{name}:{port} &"
                for listen, (name, port) in zip(listen_ports, targets, strict=True)
            ),
            "wait",
        ]
    )
    pipeline = " | ".join(
        [
            f"container | from {forwarder_image}",
            *(f"with-service-binding {name} $({service})" for name, (service, _) in services.items()),
            f"with-new-file /forward.sh {shlex.quote(script)}",
            "with-entrypoint sh,/forward.sh",
            *(f"with-exposed-port {port}" for port in listen_ports),
            "as-service --use-entrypoint",
        ]
    )
    with _up(pipeline, listen_ports, timeout) as local_ports:
        forwarded: dict[str, dict[int, int]] = {name: {} for name in services}
        for listen, (name, port) in zip(listen_ports, targets, strict=True):
            forwarded[name][port] = local_ports[listen]
        yield forwarded


@contextmanager
def _up(pipeline: str, ports: Sequence[int], timeout: float) -> Generator[dict[int, int]]:
    """Start the service that `pipeline` builds and yield a map from each of its `ports` to a localhost port."""
    if shutil.which("dagger") is None:
        pytest.skip("Dagger CLI not found in PATH")

    local_ports = {port: find_free_port() for port in ports}
    command = f"{pipeline} | up --ports " + ",".join(f"{local}:{port}" for port, local in local_ports.items())
    with tempfile.TemporaryDirectory(prefix="metaxy-dagger-") as workdir:
        log_path = Path(workdir) / "dagger.log"
        with log_path.open("wb") as log:
            # Run outside the repository so the CLI does not load the Dagger workspace.
            process = subprocess.Popen(
                ["dagger", "--progress=plain", "-c", command], cwd=workdir, stdout=log, stderr=subprocess.STDOUT
            )
            try:
                deadline = time.monotonic() + timeout
                for local_port in local_ports.values():
                    _wait_for_port(process, local_port, deadline, log_path)
                yield local_ports
            finally:
                # SIGTERM kills the CLI before it ends its spans, which then stay open until the
                # outer Dagger session ends. SIGINT stops it cleanly.
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def _wait_for_port(process: subprocess.Popen[bytes], port: int, deadline: float, log_path: Path) -> None:
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Dagger service exited with code {process.returncode}:\n{log_path.read_text()[-4000:]}")
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(f"Dagger service not ready on port {port}:\n{log_path.read_text()[-4000:]}")
