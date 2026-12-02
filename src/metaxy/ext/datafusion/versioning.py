"""DataFusion implementation of Metaxy's lazy versioning operations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import narwhals as nw
import pyarrow as pa
from datafusion import DataFrame, WindowFrame, lit, udf
from datafusion import functions as f
from datafusion.expr import Window
from narwhals.typing import FrameT
from narwhals_datafusion import is_native

from metaxy.utils.constants import TEMP_TABLE_NAME
from metaxy.versioning import VersioningEngine
from metaxy.versioning.types import HashAlgorithm

if TYPE_CHECKING:
    from narwhals.typing import Frame


def _native(frame: Frame) -> DataFrame:
    native = frame.to_native()
    if not is_native(native):
        raise TypeError("DataFusion versioning requires a frame backed by a DataFusion DataFrame.")
    return native


def _wrap_native(frame: DataFrame) -> nw.LazyFrame[Any]:
    # Narwhals discovers the adapter at runtime. DataFusion's DataFrame has no `columns` property.
    return nw.from_native(frame)  # ty: ignore[no-matching-overload]


class DataFusionVersioningEngine(VersioningEngine):
    """Keep versioning operations in lazy DataFusion plans."""

    @classmethod
    def implementation(cls) -> nw.Implementation:
        # Narwhals plugins report UNKNOWN.
        return nw.Implementation.UNKNOWN

    @classmethod
    def _supports_frame(cls, frame: Frame) -> bool:
        return is_native(frame.to_native())

    def hash_string_column(
        self,
        df: FrameT,
        source_column: str,
        target_column: str,
        hash_algo: HashAlgorithm,
        truncate_length: int | None = None,
    ) -> FrameT:
        native = _native(df)
        source = native.column(source_column).cast(pa.string())
        if hash_algo is HashAlgorithm.MD5:
            hashed = f.md5(source)
        elif hash_algo is HashAlgorithm.XXHASH64:
            import polars as pl
            import polars_hash

            def xxhash64(values: pa.Array) -> pa.Array:
                # Match Metaxy's seed-zero xxHash64.
                return (
                    pl.DataFrame({"value": values})
                    .select(polars_hash.col("value").nchash.xxhash64())
                    .to_series()
                    .to_arrow()
                )

            hash_udf = udf(xxhash64, [pa.string()], pa.uint64(), "immutable", "metaxy_xxhash64")
            hashed = hash_udf(source).cast(pa.string())
        else:
            raise ValueError(f"Unsupported DataFusion hash algorithm: {hash_algo.value}")

        if truncate_length is not None:
            hashed = f.substr(hashed, 1, truncate_length)
        return cast(FrameT, _wrap_native(native.with_column(target_column, hashed)))

    @staticmethod
    def build_map_column(df: FrameT, col_name: str, field_columns: dict[str, str]) -> FrameT:
        native = _native(df)
        map_expr = f.make_map(
            {key: native.column(source).cast(pa.string()) for key, source in field_columns.items()}
        ).cast(pa.map_(pa.string(), pa.string()))
        return cast(FrameT, _wrap_native(native.with_column(col_name, map_expr)))

    def concat_strings_over_groups(
        self,
        df: FrameT,
        source_column: str,
        target_column: str,
        group_by_columns: list[str],
        order_by_columns: list[str],
        separator: str = "|",
    ) -> FrameT:
        native = _native(df)
        window = Window(
            partition_by=[native.column(name) for name in group_by_columns],
            order_by=[native.column(name).sort(nulls_first=False) for name in order_by_columns or group_by_columns],
            window_frame=WindowFrame("rows", None, None),
        )
        result = f.string_agg(native.column(source_column).cast(pa.string()), separator).over(window)
        return cast(FrameT, _wrap_native(native.with_column(target_column, result)))

    @staticmethod
    def keep_latest_by_group(df: FrameT, group_columns: list[str], timestamp_columns: list[str]) -> FrameT:
        native = _native(df)
        ordering = f.coalesce(*(native.column(name) for name in timestamp_columns))
        rank = f.row_number(
            partition_by=[native.column(name) for name in group_columns],
            order_by=[ordering.sort(ascending=False, nulls_first=False)],
        )
        ranked = native.with_column(TEMP_TABLE_NAME, rank)
        latest = ranked.filter(ranked.column(TEMP_TABLE_NAME) == lit(1))
        return cast(FrameT, _wrap_native(latest.drop(TEMP_TABLE_NAME)))

    def _extract_metadata_fields(self, df: FrameT, col_name: str, field_mapping: dict[str, str]) -> FrameT:
        native = _native(df)
        if pa.types.is_map(native.schema().field(col_name).type):
            # Narwhals DataFusion 0.2.0 has no Map accessor.
            expressions = [
                f.map_extract(native.column(col_name), lit(key))[0].cast(pa.string()).alias(output)
                for key, output in field_mapping.items()
            ]
            return cast(FrameT, _wrap_native(native.with_columns(*expressions)))
        return super()._extract_metadata_fields(df, col_name, field_mapping)
