"""Building and deploying the documentation."""

import json
import time

import tomlkit
from dagger.telemetry import get_tracer
from dagger_clients.core import Changeset, Container, Directory, Secret, Workspace, core

from metaxy_ci.containers import dev_image, pinned_image, source, with_apt_packages
from metaxy_ci.git import UPSTREAM

# ca-certificates: mkdocstrings fetches other projects' inventories over HTTPS.
# The rest: what the Chromium that Slidev exports the slides with needs, from
# Playwright's native dependency table for Debian 13 (the same for x64 and arm64).
_DOCS_APT_PACKAGES = [
    "ca-certificates",
    "libasound2t64",
    "libatk-bridge2.0-0t64",
    "libatk1.0-0t64",
    "libatspi2.0-0t64",
    "libcairo2",
    "libcups2t64",
    "libdbus-1-3",
    "libdrm2",
    "libgbm1",
    "libglib2.0-0t64",
    "libnspr4",
    "libnss3",
    "libpango-1.0-0",
    "libx11-6",
    "libxcb1",
    "libxcomposite1",
    "libxdamage1",
    "libxext6",
    "libxfixes3",
    "libxkbcommon0",
    "libxrandr2",
]

# Builds the Slidev slides that the docs embed.
_BUN_IMAGE = pinned_image("bun")

# Content that the pages include with snippets, written by `metaxy-docs-generate`.
_GENERATED_DIR = "docs/.generated"

# The slide deck and paper that the docs serve, from outside `docs/`.
_SLIDES = "slides/2026-introducing-metaxy"
_PUBLICATION = "publications/2026-introducing-metaxy"

# Slidev builds for the site root. These make its asset and route URLs relative,
# so the deck also works below mike's version prefixes.
_SLIDEV_RELATIVE_URLS = (
    ('"/assets/', '"./assets/'),
    ('"/img/', '"./img/'),
    ("'/assets/", "'./assets/"),
    ("'/img/", "'./img/"),
    ("url(/assets/", "url(./assets/"),
    ("url(/img/", "url(./img/"),
    ('=>"/"+', '=>"./"+'),
    ('return"/"+', 'return"./"+'),
    ('"/#/', '"./#/'),
    ("'/#/", "'./#/"),
)


async def docs_container(ws: Workspace) -> Container:
    """A container that builds the documentation, with the source tree."""
    return (
        with_apt_packages(await dev_image(ws), _DOCS_APT_PACKAGES)
        .with_file("/usr/local/bin/bun", core().container().from_(_BUN_IMAGE).file("/usr/local/bin/bun"))
        # Kept across builds, so `bun install` and the Chromium download run once.
        .with_mounted_cache("/root/.bun/install/cache", core().cache_volume("bun-install-cache"))
        .with_mounted_cache("/root/.cache/ms-playwright", core().cache_volume("ms-playwright"))
        .with_directory(".", source(ws))
    )


async def generate(ws: Workspace) -> Changeset:
    """The changes to the generated documentation content."""
    before = ws.directory("/", include=[f"{_GENERATED_DIR}/**"])
    generated = (await docs_container(ws)).with_exec(["metaxy-docs-generate"]).directory(_GENERATED_DIR)
    return before.without_directory(_GENERATED_DIR).with_directory(_GENERATED_DIR, generated).changes(before)


# Rewrites the built files in place, so their contents never pass through the Dagger API.
_RELATIVIZE_SCRIPT = """
import json, sys
from pathlib import Path
replacements = json.loads(sys.argv[1])
for path in Path("dist").rglob("*"):
    if path.suffix in {".html", ".js", ".css"}:
        text = path.read_text()
        for old, new in replacements:
            text = text.replace(old, new)
        path.write_text(text)
"""


def _slides(ctr: Container) -> Directory:
    """The built slide deck with relative URLs."""
    return (
        ctr.with_workdir(_SLIDES)
        .with_exec(["bun", "install", "--frozen-lockfile"])
        .with_exec(["bun", "run", "build", "--", "introducing-metaxy.md", "--out", "dist", "--base", "/"])
        .with_exec(["python", "-c", _RELATIVIZE_SCRIPT, json.dumps(_SLIDEV_RELATIVE_URLS)])
        .directory("dist")
    )


async def site_container(ws: Workspace) -> Container:
    """The documentation container with the slides and the paper placed below `docs/`."""
    ctr = await docs_container(ws)
    with get_tracer().start_as_current_span("build the slides"):
        slides = await _slides(ctr).sync()
    return (
        ctr.with_directory(f"docs/{_SLIDES}/dist", slides)
        .with_file(f"docs/{_SLIDES}/intro.md", ctr.file(f"{_SLIDES}/intro.md"))
        .with_directory(f"docs/{_PUBLICATION}", ctr.directory(_PUBLICATION))
    )


async def site(ws: Workspace) -> Directory:
    """The built documentation site."""
    return (await site_container(ws)).with_exec(["zensical", "build", "--strict"]).directory("site")


def _with_gh_pages_access(ctr: Container, github_token: Secret) -> Container:
    """`ctr` with git set up to fetch and push the gh-pages branch."""
    return (
        ctr.with_secret_variable("GITHUB_TOKEN", github_token)
        .with_exec(["git", "config", "--global", "user.name", "github-actions[bot]"])
        .with_exec(["git", "config", "--global", "user.email", "github-actions[bot]@users.noreply.github.com"])
        # Reads the token from the environment at push time, so it is never written to disk.
        .with_exec(
            [
                "git",
                "config",
                "--global",
                "credential.helper",
                '!f() { echo username=x-access-token; echo "password=$GITHUB_TOKEN"; }; f',
            ]
        )
        .with_exec(
            ["sh", "-c", 'git remote set-url origin "$1" 2>/dev/null || git remote add origin "$1"', "-", UPSTREAM]
        )
        # A new value on every call, so gh-pages is always fetched and pushed again.
        .with_env_variable("DEPLOY_STARTED_AT", str(time.time_ns()))
    )


def _on_latest_gh_pages(mike_args: list[str]) -> list[str]:
    """A command that runs mike on the latest remote gh-pages.

    Deployments of other versions, such as previews of other pull requests, can push to
    gh-pages at the same time. When one of them pushes first, mike runs again on top of it.
    """
    return [
        "sh",
        "-c",
        'for i in 1 2 3 4 5; do git fetch origin +gh-pages:gh-pages && mike "$@" && exit 0; sleep $((i * 10)); done; exit 1',
        "-",
        *mike_args,
    ]


async def deploy(
    ws: Workspace, version: str, github_token: Secret, alias: str, default: str, prerelease: bool, hidden: bool
) -> None:
    """Build the documentation and push it to the gh-pages branch with mike."""
    tracer = get_tracer()
    with tracer.start_as_current_span("build the documentation container"):
        ctr = await (await site_container(ws)).with_directory(".git", ws.git().directory()).sync()
    if prerelease:
        config = tomlkit.parse(await ctr.file("zensical.toml").contents())
        config["project"]["extra"]["pre_release"] = True
        ctr = ctr.with_new_file("zensical.toml", tomlkit.dumps(config))
    ctr = _with_gh_pages_access(ctr, github_token)
    with tracer.start_as_current_span("deploy the documentation with mike"):
        ctr = await ctr.with_exec(
            _on_latest_gh_pages(
                [
                    "deploy",
                    "--push",
                    "--ignore-remote-status",
                    # The version selector does not list hidden versions.
                    *(["--prop-set", "hidden=true"] if hidden else []),
                    *(["--update-aliases", version, alias] if alias else [version]),
                ]
            )
        ).sync()
    if default:
        with tracer.start_as_current_span("set the default version"):
            await ctr.with_exec(
                _on_latest_gh_pages(["set-default", "--push", "--ignore-remote-status", default])
            ).sync()


async def delete(ws: Workspace, version: str, github_token: Secret) -> None:
    """Remove a documentation version from the gh-pages branch with mike."""
    ctr = _with_gh_pages_access(
        (await docs_container(ws)).with_directory(".git", ws.git().directory()), github_token
    ).with_exec(["git", "fetch", "origin", "+gh-pages:gh-pages"])
    deployed = json.loads(await ctr.with_exec(["mike", "list", "--json", "--ignore-remote-status"]).stdout())
    # Pull requests whose preview was never deployed have nothing to remove.
    if version in {info["version"] for info in deployed}:
        await ctr.with_exec(_on_latest_gh_pages(["delete", "--push", "--ignore-remote-status", version])).sync()
