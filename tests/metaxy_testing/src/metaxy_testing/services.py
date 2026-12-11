"""Container services for tests, run with the Dagger Python client.

The client provisions an engine when none is running. Inside a Dagger exec
with nested access it joins the parent session instead, so the same fixtures
work on a developer machine and inside `dagger check`.
"""

import os
import socket
from collections.abc import AsyncGenerator, Callable, Generator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import anyio
import dagger
import pytest
from anyio.from_thread import start_blocking_portal
from dagger_clients.core import PortForward, Query, Service, core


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


@dataclass(frozen=True, eq=False)
class ServiceSpec:
    """A container image run as a service with `ports` exposed.

    `args` replaces the image's command; the entrypoint still runs.
    `bindings` maps a hostname to another service, which this service reaches under that hostname.
    """

    image: str
    ports: Sequence[int]
    env: Mapping[str, str] = field(default_factory=dict)
    args: Sequence[str] = ()
    bindings: Mapping[str, "ServiceSpec"] = field(default_factory=dict)


@contextmanager
def dagger_service(
    config: pytest.Config,
    image: str,
    ports: Sequence[int],
    *,
    env: Mapping[str, str] | None = None,
    args: Sequence[str] = (),
) -> Generator[dict[int, int]]:
    """Run `image` as a Dagger service and yield a map from each of its `ports` to a forwarded localhost port.

    `args` replaces the image's command; the entrypoint still runs.
    Skips the test when pytest runs with `--skip-services`.
    """
    with dagger_services(config, {"service": ServiceSpec(image, ports, env=env or {}, args=args)}) as forwarded:
        yield forwarded["service"]


@contextmanager
def dagger_services(config: pytest.Config, services: Mapping[str, ServiceSpec]) -> Generator[dict[str, dict[int, int]]]:
    """Run `services` in one Dagger session and yield, for each name, a map from its ports to localhost ports.

    Each spec is one service in the session: a service that another one binds is the instance that the test process
    reaches through its forwarded ports.
    Skips the test when pytest runs with `--skip-services`.
    """
    if config.getoption("--skip-services"):
        pytest.skip("Service tests are disabled with --skip-services")
    with start_blocking_portal() as portal, portal.wrap_async_context_manager(_tunnels(services)) as forwarded:
        yield forwarded


@asynccontextmanager
async def _tunnels(services: Mapping[str, ServiceSpec]) -> AsyncGenerator[dict[str, dict[int, int]]]:
    async with dagger.Connection() as session:
        dag = core(session=session)
        built: dict[int, Service] = {}

        def build(spec: ServiceSpec) -> Service:
            if id(spec) not in built:
                built[id(spec)] = _service(dag, spec, build)
            return built[id(spec)]

        forwarded = {name: {port: find_free_port() for port in spec.ports} for name, spec in services.items()}
        async with anyio.create_task_group() as tg:
            for name, spec in services.items():
                tunnel = dag.host().tunnel(
                    build(spec),
                    ports=[PortForward(backend=port, frontend=local) for port, local in forwarded[name].items()],
                )
                tg.start_soon(tunnel.start)
        yield forwarded


def _service(dag: Query, spec: ServiceSpec, build: Callable[[ServiceSpec], Service]) -> Service:
    ctr = dag.container().from_(spec.image)
    for name, value in spec.env.items():
        ctr = ctr.with_env_variable(name, value)
    for alias, bound in spec.bindings.items():
        ctr = ctr.with_service_binding(alias, build(bound))
    for port in spec.ports:
        ctr = ctr.with_exposed_port(port)
    return ctr.as_service(args=list(spec.args), use_entrypoint=True) if spec.args else ctr.as_service()
