"""The `metaxy-ci` module's entrypoint."""

from typing import Annotated

from dagger import Doc, check, function, object_type
from dagger_clients.core import Container, Secret, Workspace

from metaxy_ci import plugin
from metaxy_ci.args import AptPackages, Extras, Groups, Overrides, PythonVersion
from metaxy_ci.containers import dev_container, image
from metaxy_ci.docs import Docs
from metaxy_ci.tests import ExtraTestSuites, TestSuites, suite_names


@object_type
class MetaxyCi:
    """CI pipelines for Metaxy."""

    ws: Workspace
    motherduck_token: Annotated[
        Secret | None, Doc("MotherDuck token for the MotherDuck tests, which are skipped without it.")
    ] = None
    codecov_token: Annotated[
        Secret | None, Doc("Codecov token. With it, the test suites upload coverage to Codecov on the main branch.")
    ] = None
    python_version: Annotated[str, Doc("Python version the test suites run on, e.g. 3.13.")] = "3.11"
    full: Annotated[
        bool, Doc("Run every test. Otherwise the test suites skip the tests that the changes since main do not affect.")
    ] = False

    @function
    async def image(
        self,
        python_version: PythonVersion = "3.11",
        extras: Extras = None,
        groups: Groups = None,
        overrides: Overrides = None,
        apt_packages: AptPackages = None,
    ) -> Container:
        """A container with Metaxy and the selected extras and dependency groups installed.

        Default dependency groups are installed only when listed in `groups`.
        """
        return await image(self.ws, python_version, extras, groups, overrides, apt_packages)

    @function
    async def tests(self) -> TestSuites:
        """The test suites in tests.toml that `dagger check` runs."""
        config = await self.ws.file("tests.toml").contents()
        return TestSuites(
            names=suite_names(config, extra=False),
            ws=self.ws,
            config=config,
            python_version=self.python_version,
            full=self.full,
            motherduck_token=self.motherduck_token,
            codecov_token=self.codecov_token,
        )

    @function
    async def extra_tests(self) -> ExtraTestSuites:
        """The heavy and compat test suites in tests.toml, which `dagger check` leaves out."""
        config = await self.ws.file("tests.toml").contents()
        return ExtraTestSuites(
            names=suite_names(config, extra=True),
            ws=self.ws,
            config=config,
            python_version=self.python_version,
            full=self.full,
            motherduck_token=self.motherduck_token,
            codecov_token=self.codecov_token,
        )

    @check
    @function
    async def deadcode(self) -> None:
        """Find unused code in src with deadcode."""
        await (await dev_container(self.ws)).with_exec(["deadcode", "src"]).sync()

    @check
    @function
    async def dprint(self) -> None:
        """Check TOML and JSON formatting with dprint."""
        # Every file, so dprint also checks the files the suites leave out.
        await (
            (await dev_container(self.ws))
            .with_directory(".", self.ws.directory("/", exclude=[".git"], gitignore=True))
            .with_exec(["dprint", "check"])
            .sync()
        )

    @function
    def docs(self) -> Docs:
        """The documentation: its content, the site build, the code block tests and the deployments."""
        return Docs(ws=self.ws)

    @check
    @function
    async def claude_plugin(self) -> None:
        """Validate the Claude Code plugin manifest and the files it references."""
        await plugin.validate(self.ws)
