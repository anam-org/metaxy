"""Delta Lake storage implemented with delta-rs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

import narwhals as nw
import polars as pl
from narwhals.typing import Frame
from pydantic import AfterValidator, Field

from metaxy._decorators import public
from metaxy.metadata_store.io_handler import IOHandler
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.metadata_store.table_ref import TableRef
from metaxy.metadata_store.utils import normalize_location, sanitize_uri
from metaxy.models.feature_spec import Partition
from metaxy.models.types import FeatureKey
from metaxy.utils import collect_to_polars


@public
@dataclass(frozen=True, slots=True)
class DeltaTableIdentifier(TableRef):
    """Identifies a Delta Lake table by its URI."""

    uri: str | Path
    storage_options: dict[str, Any] = field(default_factory=dict, hash=False)
    write_options: dict[str, Any] = field(default_factory=dict, hash=False)

    def table_parts(self) -> tuple[str, ...]:
        return (str(self.uri),)


@public
class DeltaStorageConfig(StorageConfig):
    """Storage configuration for Delta Lake tables under `location`.

    Local paths are resolved to absolute paths.

    Attributes:
        layout: `"nested"` stores each feature in a directory per key part, `"flat"` in one directory per feature.
        storage_options: Storage backend options passed to delta-rs.
        write_options: Options passed to [`deltalake.write_deltalake`][deltalake.write_deltalake].
    """

    location: Annotated[str, AfterValidator(normalize_location)]
    layout: Literal["flat", "nested"] = "nested"
    storage_options: dict[str, Any] = Field(default_factory=dict)
    write_options: dict[str, Any] = Field(default_factory=dict)

    def resolve(self, key: FeatureKey) -> DeltaTableIdentifier:
        table_path = "/".join(part for part in key.parts if part) if self.layout == "nested" else key.table_name
        return DeltaTableIdentifier(
            uri=f"{self.location}/{table_path}.delta",
            storage_options=self.storage_options,
            write_options=self.write_options,
        )

    def display(self) -> str:
        return sanitize_uri(self.location)


@public
class PolarsDeltaHandler(IOHandler[None, DeltaTableIdentifier]):
    """Reads and writes Delta Lake tables with delta-rs and Polars."""

    def can_handle(self, storage_config: StorageConfig) -> bool:
        return isinstance(storage_config, DeltaStorageConfig)

    def read(
        self,
        conn: None,  # noqa: ARG002
        table_id: DeltaTableIdentifier,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        if not self.has_table(None, table_id):
            return None
        lazy = nw.from_native(pl.scan_delta(str(table_id.uri), storage_options=table_id.storage_options or None))
        if filters:
            lazy = lazy.filter(*filters)
        if columns is not None:
            lazy = lazy.select(columns)
        return lazy

    def write(
        self,
        conn: None,  # noqa: ARG002
        table_id: DeltaTableIdentifier,
        df: Frame,
        *,
        auto_create_tables: bool,  # noqa: ARG002
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        import deltalake

        if partitions and (transformed := [p.name for p in partitions if p.transform != "identity"]):
            raise ValueError(f"Delta Lake tables support only identity partitions, got transforms for {transformed}.")
        # delta-rs does not support Polars Enum columns
        frame = collect_to_polars(df).with_columns(pl.selectors.by_dtype(pl.Enum).cast(pl.Utf8))
        options: dict[str, Any] = {
            "mode": "append",
            "schema_mode": "merge",
            "storage_options": table_id.storage_options or None,
            "partition_by": [p.column for p in partitions] if partitions else None,
            **table_id.write_options,
        }
        deltalake.write_deltalake(
            str(table_id.uri),
            frame.to_arrow(),
            mode=options.pop("mode"),
            **options,
        )

    def has_table(
        self,
        conn: None,  # noqa: ARG002
        table_id: DeltaTableIdentifier,
    ) -> bool:
        # `deltalake.DeltaTable.is_deltatable()` sometimes hangs when called from several threads,
        # so existence is checked by opening the table instead.
        from deltalake.exceptions import TableNotFoundError

        try:
            self._open_table(table_id, without_files=True)
        except TableNotFoundError:
            return False
        return True

    def drop(
        self,
        conn: None,  # noqa: ARG002
        table_id: DeltaTableIdentifier,
    ) -> None:
        if self.has_table(None, table_id):
            self._open_table(table_id, without_files=True).delete()

    def delete(
        self,
        conn: None,
        table_id: DeltaTableIdentifier,
        filters: Sequence[nw.Expr] | None,
    ) -> None:
        """Hard-delete rows with the native Delta `DELETE` operation.

        Note:
            Ibis (`ibis-framework`) converts the Narwhals filters to SQL. It is included in the `delta` extras.
        """
        lazy = self.read(conn, table_id)
        if lazy is None:
            return
        if not filters:
            self._open_table(table_id).delete()
            return

        from metaxy.metadata_store.utils import narwhals_expr_to_sql_predicate

        predicate = narwhals_expr_to_sql_predicate(filters, lazy.collect_schema(), dialect="datafusion")
        self._open_table(table_id).delete(predicate=predicate)

    def get_store_metadata(self, table_id: DeltaTableIdentifier) -> dict[str, Any]:
        return {"uri": str(table_id.uri)}

    def _open_table(self, table_id: DeltaTableIdentifier, *, without_files: bool = False) -> Any:
        import deltalake

        return deltalake.DeltaTable(
            str(table_id.uri), storage_options=table_id.storage_options or None, without_files=without_files
        )
