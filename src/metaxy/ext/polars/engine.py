from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from metaxy._decorators import public
from metaxy.metadata_store.connector import ReadOnlyConnector
from metaxy.metadata_store.query_engine import QueryEngine
from metaxy.metadata_store.types import AccessMode
from metaxy.versioning import VersioningEngine
from metaxy.versioning.types import HashAlgorithm

if TYPE_CHECKING:
    from metaxy.models.plan import FeaturePlan


@public
class PolarsEngine(QueryEngine[None]):
    """Query engine for backends that use Polars for versioning (e.g. Delta, Lance).

    Has no persistent connection — connectors receive ``None`` and manage their own I/O.

    Example:
        ```toml title="metaxy.toml"
        [stores.dev.engine]
        type = "metaxy.ext.polars.engine.PolarsEngine"

        [stores.dev.storage]
        type = "metaxy.ext.delta.DeltaStorage"
        location = "/path/to/metaxy"
        ```
    """

    def __init__(self, *, connectors: Sequence[ReadOnlyConnector[None, Any, Any]] | None = None) -> None:
        super().__init__(connectors=connectors)
        from metaxy.ext.polars.versioning import PolarsVersioningEngine

        self._versioning_engine_cls = PolarsVersioningEngine

    def _create_default_connectors(self) -> list[ReadOnlyConnector[None, Any, Any]]:
        from metaxy.ext.polars.connectors.delta import PolarsDeltaConnector
        from metaxy.ext.polars.connectors.iceberg import PolarsIcebergConnector
        from metaxy.ext.polars.connectors.lance import PolarsLanceConnector
        from metaxy.ext.polars.connectors.lancedb import PolarsLanceDBConnector

        return [PolarsDeltaConnector(), PolarsIcebergConnector(), PolarsLanceConnector(), PolarsLanceDBConnector()]

    @property
    def connection(self) -> None:
        return None

    def open(self, mode: AccessMode) -> None:  # noqa: ARG002
        pass

    def close(self) -> None:
        pass

    def get_default_hash_algorithm(self) -> HashAlgorithm:
        return HashAlgorithm.XXHASH32

    def validate_hash_algorithm_support(self, algorithm: HashAlgorithm) -> None:
        from metaxy.ext.polars.versioning import PolarsVersioningEngine
        from metaxy.metadata_store.exceptions import HashAlgorithmNotSupportedError

        supported = PolarsVersioningEngine.supported_hash_algorithms()
        if algorithm not in supported:
            raise HashAlgorithmNotSupportedError(
                f"Hash algorithm '{algorithm.value}' not supported. "
                f"Supported algorithms: {', '.join(a.value for a in sorted(supported, key=lambda a: a.value))}"
            )

    @contextmanager
    def _create_versioning_engine(self, plan: FeaturePlan) -> Generator[VersioningEngine]:
        from metaxy.ext.polars.versioning import PolarsVersioningEngine

        yield PolarsVersioningEngine(plan=plan)

    def display(self) -> str:
        return "PolarsEngine()"
