"""Lance dataset handler — reads and writes Lance datasets with the `lance` package and Polars."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import narwhals as nw
import polars as pl
from narwhals.typing import Frame

from metaxy._decorators import public
from metaxy.ext.lance import LanceStorageConfig, LanceTableIdentifier
from metaxy.metadata_store.io_handler import IOHandler
from metaxy.models.feature_spec import Partition
from metaxy.utils import collect_to_polars


@public
class PolarsLanceHandler(IOHandler[None, LanceStorageConfig, LanceTableIdentifier]):
    """Reads and writes [Lance](https://lance.org/) datasets with the `lance` package and Polars.

    Requires the `lance` extras.
    """

    def read(
        self,
        conn: None,
        table_id: LanceTableIdentifier,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        if not self.has_table(conn, table_id):
            return None
        import lance

        # Lance cannot convert every PyArrow filter expression to Substrait, so Polars applies the filters.
        lazy = nw.from_native(pl.scan_pyarrow_dataset(lance.dataset(table_id.uri), allow_pyarrow_filter=False))
        if filters:
            lazy = lazy.filter(*filters)
        if columns is not None:
            lazy = lazy.select(columns)
        return lazy

    def write(
        self,
        conn: None,
        table_id: LanceTableIdentifier,
        df: Frame,
        *,
        auto_create_tables: bool,  # noqa: ARG002
        partitions: Sequence[Partition] | None = None,  # noqa: ARG002
    ) -> None:
        import lance

        mode = "append" if self.has_table(conn, table_id) else "create"
        lance.write_dataset(collect_to_polars(df).to_arrow(), table_id.uri, mode=mode)

    def has_table(
        self,
        conn: None,  # noqa: ARG002
        table_id: LanceTableIdentifier,
    ) -> bool:
        import lance

        try:
            lance.dataset(table_id.uri)
        except ValueError:
            return False
        return True

    def drop(
        self,
        conn: None,  # noqa: ARG002
        table_id: LanceTableIdentifier,
    ) -> None:
        import lance

        lance.LanceDataset.drop(table_id.uri, ignore_not_found=True)

    def delete(
        self,
        conn: None,
        table_id: LanceTableIdentifier,
        filters: Sequence[nw.Expr] | None,
    ) -> None:
        lazy = self.read(conn, table_id)
        if lazy is None:
            return
        import lance

        dataset = lance.dataset(table_id.uri)
        if not filters:
            dataset.delete("true")
            return

        from metaxy.metadata_store.utils import narwhals_expr_to_sql_predicate, unquote_identifiers

        # Lance takes a single SQL `WHERE` clause with unquoted identifiers.
        dataset.delete(
            narwhals_expr_to_sql_predicate(
                nw.all_horizontal(list(filters), ignore_nulls=False),
                lazy.collect_schema(),
                dialect="datafusion",
                extra_transforms=unquote_identifiers(),
            )
        )
