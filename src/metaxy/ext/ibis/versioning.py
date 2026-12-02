"""Ibis implementation of VersioningEngine.

CRITICAL: This implementation NEVER materializes lazy expressions.
All operations stay in the lazy Ibis world for SQL execution.
"""

from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Protocol, cast

import narwhals as nw
from narwhals.typing import FrameT

from metaxy.models.plan import FeaturePlan
from metaxy.utils.constants import TEMP_TABLE_NAME
from metaxy.versioning.engine import VersioningEngine
from metaxy.versioning.types import HashAlgorithm

if TYPE_CHECKING:
    import ibis.expr.types as ir


class IbisHashFn(Protocol):
    def __call__(self, expr: "ir.Value") -> "ir.StringValue": ...


class IbisVersioningEngine(VersioningEngine):
    """Provenance engine using Ibis for SQL databases.

    !!!info
        This implementation never leaves the lazy world.
        All operations stay as Ibis expressions and eventually get compiled to SQL.
    """

    def __init__(
        self,
        plan: FeaturePlan,
        hash_functions: dict[HashAlgorithm, IbisHashFn],
    ) -> None:
        """Initialize the Ibis engine.

        Args:
            plan: Feature plan to track provenance for
            backend: Ibis backend instance (e.g., ibis.duckdb.connect())
            hash_functions: Mapping from HashAlgorithm to Ibis hash functions.
                Each function takes an Ibis expression and returns an Ibis expression.
        """
        super().__init__(plan)
        self.hash_functions: dict[HashAlgorithm, IbisHashFn] = hash_functions

    @classmethod
    def implementation(cls) -> nw.Implementation:
        return nw.Implementation.IBIS

    def hash_string_column(
        self,
        df: FrameT,
        source_column: str,
        target_column: str,
        hash_algo: HashAlgorithm,
        truncate_length: int | None = None,
    ) -> FrameT:
        """Hash a string column using Ibis hash functions.

        Args:
            df: Narwhals DataFrame backed by Ibis
            source_column: Name of string column to hash
            target_column: Name for the new column containing the hash
            hash_algo: Hash algorithm to use
            truncate_length: Optional length to truncate hash to. If None, no truncation.

        Returns:
            Narwhals DataFrame with new hashed column added, backed by Ibis.
            The source column remains unchanged.
        """
        if hash_algo not in self.hash_functions:
            raise ValueError(
                f"Hash algorithm {hash_algo} not supported by this Ibis backend. "
                f"Supported: {list(self.hash_functions.keys())}"
            )

        # Import ibis lazily (module-level import restriction)
        import ibis.expr.types

        # Convert to Ibis table
        assert df.implementation == nw.Implementation.IBIS, "Only Ibis DataFrames are accepted"
        ibis_table: ibis.expr.types.Table = cast(ibis.expr.types.Table, df.to_native())

        # Get hash function
        hash_fn = self.hash_functions[hash_algo]

        # Apply hash to source column
        # Hash functions are responsible for returning strings
        hashed = hash_fn(ibis_table[source_column])

        # Apply truncation if specified
        if truncate_length is not None:
            hashed = hashed[0:truncate_length]

        # Add new column with the hash
        result_table = ibis_table.mutate(**{target_column: hashed})

        # Convert back to Narwhals
        return cast(FrameT, nw.from_native(result_table))

    @staticmethod
    def build_map_column(
        df: FrameT,
        col_name: str,
        field_columns: dict[str, str],
    ) -> FrameT:
        """Build a Map(String, String) column from existing columns using ibis.map()."""
        import ibis
        import ibis.expr.types

        assert df.implementation == nw.Implementation.IBIS, "Only Ibis DataFrames are accepted"
        ibis_table: ibis.expr.types.Table = cast(ibis.expr.types.Table, df.to_native())
        keys = ibis.array([ibis.literal(name) for name in field_columns])
        values = ibis.array([ibis_table[src_col].cast("string") for src_col in field_columns.values()])
        return cast(FrameT, nw.from_native(ibis_table.mutate(**{col_name: ibis.map(keys, values)})))

    def concat_strings_over_groups(
        self,
        df: FrameT,
        source_column: str,
        target_column: str,
        group_by_columns: list[str],
        order_by_columns: list[str],
        separator: str = "|",
    ) -> FrameT:
        """Concatenate string values within groups using Ibis window functions.

        Uses group_concat with ordering to concatenate values in deterministic order.
        All rows in the same group receive identical concatenated values.
        """
        import ibis
        import ibis.expr.types

        assert df.implementation == nw.Implementation.IBIS, "Only Ibis DataFrames are accepted"
        ibis_table: ibis.expr.types.Table = cast(ibis.expr.types.Table, df.to_native())

        # Create window spec with ordering for deterministic results
        # Fall back to group_by columns for ordering if no explicit order_by columns
        effective_order_by = order_by_columns if order_by_columns else group_by_columns
        window = ibis.window(
            group_by=group_by_columns,
            order_by=[ibis_table[col] for col in effective_order_by],
        )

        # Use group_concat over window to concatenate values
        concat_expr = ibis_table[source_column].cast("string").group_concat(sep=separator).over(window)
        ibis_table = ibis_table.mutate(**{target_column: concat_expr})

        return cast(FrameT, nw.from_native(ibis_table))

    def concat_strings_by_group(
        self,
        df: FrameT,
        columns: Mapping[str, str],
        group_by_columns: list[str],
        order_by_columns: list[str],
        separator: str = "|",
    ) -> FrameT:
        """Reduce to one row per group and concatenate string values with an ordered `group_concat`."""
        import ibis.expr.types

        assert df.implementation == nw.Implementation.IBIS, "Only Ibis DataFrames are accepted"
        ibis_table: ibis.expr.types.Table = cast(ibis.expr.types.Table, df.to_native())
        result = ibis_table.group_by(group_by_columns).aggregate(
            **{
                target: ibis_table[source]
                .cast("string")
                .group_concat(
                    sep=separator,
                    order_by=[ibis_table[col].asc(nulls_first=False) for col in [*order_by_columns, *columns]],
                )
                for source, target in columns.items()
            }
        )
        return cast(FrameT, nw.from_native(result))

    @staticmethod
    def keep_latest_by_group(
        df: FrameT,
        group_columns: list[str],
        timestamp_columns: list[str],
    ) -> FrameT:
        """Keep only the latest row per group based on timestamp columns.

        Keeps one whole row with each group's latest timestamp. Filters on the result's
        group columns can be pushed into the table scan. All operations remain lazy Ibis expressions.

        Args:
            df: Narwhals DataFrame/LazyFrame backed by Ibis
            group_columns: Columns to group by (typically ID columns)
            timestamp_columns: Column names to coalesce for ordering (uses first non-null value)

        Returns:
            Narwhals DataFrame/LazyFrame with only the latest row per group
        """
        # Import ibis lazily
        import ibis
        import ibis.expr.types

        # Convert to Ibis table
        assert df.implementation == nw.Implementation.IBIS, "Only Ibis DataFrames are accepted"

        ibis_table: ibis.expr.types.Table = cast(ibis.expr.types.Table, df.to_native())

        timestamps = [ibis_table[col] for col in timestamp_columns]
        # `argmax` skips null orderings, so rows without timestamps get the earliest timestamp every backend supports.
        earliest = ibis.literal(datetime(1970, 1, 1), type=timestamps[0].type())
        ordering_expr = cast(ibis.expr.types.Column, ibis.coalesce(*timestamps, earliest))
        # One aggregation keeps a whole row per group; per-column aggregates can mix tied rows and skip nulls.
        # The group columns stay plain aggregation keys, so engines can push filters on them into the table scan.
        other_columns = [col for col in ibis_table.columns if col not in group_columns]
        row = cast(ibis.expr.types.StructColumn, ibis.struct({col: ibis_table[col] for col in other_columns}))
        result_table = (
            ibis_table.group_by(group_columns)
            .aggregate(**{TEMP_TABLE_NAME: row.argmax(ordering_expr)})
            .unpack(TEMP_TABLE_NAME)
            .select(*ibis_table.columns)
        )

        # Convert back to Narwhals
        return cast(FrameT, nw.from_native(result_table))
