"""PostgreSQL table connector with JSON/Struct round-tripping."""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import narwhals as nw
import polars as pl
from narwhals.typing import Frame

from metaxy._decorators import public
from metaxy.ext.ibis.connectors.native import IbisTableConnector
from metaxy.metadata_store.exceptions import TableNotFoundError
from metaxy.metadata_store.system.keys import METAXY_SYSTEM_KEY_PREFIX
from metaxy.metadata_store.table_ref import SQLTableRef
from metaxy.models.constants import (
    METAXY_DATA_VERSION_BY_FIELD,
    METAXY_PROVENANCE_BY_FIELD,
)
from metaxy.models.feature import current_graph
from metaxy.models.feature_spec import Partition
from metaxy.utils import collect_to_polars

if TYPE_CHECKING:
    import ibis
    from ibis.backends.sql import SQLBackend
    from ibis.expr.datatypes import DataType
    from ibis.expr.schema import Schema as IbisSchema

_METAXY_STRUCT_COLUMNS = frozenset({METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD})


def _can_match_key_in_sql(dtype: DataType) -> bool:
    """Whether PostgreSQL equality can identify every match in the decoded column."""
    import ibis.expr.datatypes as dt

    if isinstance(dtype, dt.Array):
        dtype = dtype.value_type
    # Ibis represents both TIME and TIMETZ as Time. Decoding the latter drops its UTC offset.
    return isinstance(dtype, (dt.Boolean, dt.Numeric, dt.String, dt.Binary, dt.Date, dt.Timestamp, dt.UUID))


def _group_key_equality(left: ibis.Value, right: ibis.Value) -> ibis.Value:
    """Compare keys as Polars will see them, with a hash-joinable equality."""
    import ibis

    dtype = left.type()
    if dtype.is_array():
        # JSON arrays preserve shape and null elements, and drop PostgreSQL's custom lower bounds.
        @ibis.udf.scalar.builtin(signature=((dtype,), "jsonb"))
        def to_jsonb(value): ...  # noqa: ANN001, ANN202

        left, right = to_jsonb(left), to_jsonb(right)
    if dtype.nullable:
        # PostgreSQL array equality matches null elements.
        return ibis.array([left]) == ibis.array([right])
    return left == right


@public
class PostgreSQLTableConnector(IbisTableConnector):
    """SQL storage connector for PostgreSQL with JSON/Struct round-tripping.

    PostgreSQL has no Map or Struct types, so Struct columns are stored as `JSONB`.

    Example: Keep user-defined Struct columns as they are
        ```toml title="metaxy.toml"
        [[stores.dev.connectors]]
        type = "metaxy.ext.postgresql.PostgreSQLTableConnector"
        auto_cast_struct_for_jsonb = false
        ```

    Args:
        auto_cast_struct_for_jsonb: Whether to store all Struct columns as `JSONB`.
            Metaxy system columns are always stored as `JSONB`.
    """

    def __init__(self, *, auto_cast_struct_for_jsonb: bool = True) -> None:
        self.auto_cast_struct_for_jsonb = auto_cast_struct_for_jsonb

    def read(
        self,
        conn: SQLBackend,
        table_ref: SQLTableRef,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        nw_lazy = super().read(conn, table_ref, filters=filters, columns=columns)
        if nw_lazy is None:
            return None
        schema = conn.table(table_ref.table_name, database=table_ref.database).schema()
        return self._decode_rows(table_ref.table_name, schema, nw_lazy, columns)

    def _read_materialization_candidates(
        self,
        conn: SQLBackend,
        table_ref: SQLTableRef,
        *,
        filters: Sequence[nw.Expr],
        columns: Sequence[str],
        predicate: nw.Expr,
        group_columns: list[str],
    ) -> nw.LazyFrame[Any] | None:
        if type(self).read is not PostgreSQLTableConnector.read:
            return super()._read_materialization_candidates(
                conn, table_ref, filters=filters, columns=columns, predicate=predicate, group_columns=group_columns
            )
        # Restrict the SQL relation before collecting rows for JSON decoding in Polars.
        rows = super().read(conn, table_ref, filters=filters, columns=columns)
        if rows is None:
            return None
        schema = conn.table(table_ref.table_name, database=table_ref.database).schema()
        if any(col in _METAXY_STRUCT_COLUMNS or not _can_match_key_in_sql(schema[col]) for col in group_columns):
            # For example, JSON objects with different fields can decode to the same struct.
            decoded = self._decode_rows(table_ref.table_name, schema, rows, columns)
            return self._filter_candidate_groups(decoded, predicate, group_columns)
        history = rows.to_native()
        keys = rows.filter(predicate).select(group_columns).to_native()
        predicates = [_group_key_equality(history[col], keys[col]) for col in group_columns]
        matching = nw.from_native(history.semi_join(keys, predicates))
        return self._decode_rows(table_ref.table_name, schema, matching, columns)

    def _decode_rows(
        self, table_name: str, original_schema: IbisSchema, nw_lazy: nw.LazyFrame[Any], columns: Sequence[str] | None
    ) -> nw.LazyFrame[Any]:
        json_columns_to_parse = self._get_json_columns_for_struct(original_schema)

        pl_df = collect_to_polars(nw_lazy)
        pl_df = self._parse_json_to_struct_columns(pl_df, json_columns_to_parse)
        pl_df = self._cast_empty_system_struct_columns(pl_df, table_name, json_columns_to_parse)

        is_system_table = table_name.startswith(METAXY_SYSTEM_KEY_PREFIX)
        self._validate_required_system_struct_columns(
            pl_df,
            table_name,
            json_columns_to_parse,
            require_all_system_columns=columns is None and not is_system_table,
        )

        # Present the metaxy versioning columns as Map to callers, matching every other store.
        pl_df = self._structs_to_maps(pl_df)

        return nw.from_native(pl_df.lazy())

    def write(
        self,
        conn: SQLBackend,
        table_ref: SQLTableRef,
        df: Frame,
        *,
        auto_create_tables: bool,
        partitions: Sequence[Partition] | None = None,  # noqa: ARG002
    ) -> None:
        table_name, database = table_ref.table_name, table_ref.database
        original_pl_df = self._maps_to_structs(collect_to_polars(df), table_name)
        transformed_pl_df = self._encode_struct_columns(original_pl_df)

        if not self.has_table(conn, table_ref):
            if not auto_create_tables:
                raise TableNotFoundError(
                    f"Table '{table_ref.qualified_name}' does not exist. "
                    "Enable auto_create_tables=True to automatically create tables, "
                    "or use proper database migration tools like Alembic to create the table first."
                )

            auto_create_schema = self._build_auto_create_schema(original_pl_df, transformed_pl_df)
            self._warn_auto_create_table(table_ref.qualified_name)
            if auto_create_schema is None:
                conn.create_table(table_name, obj=transformed_pl_df, database=database)
                return

            conn.create_table(table_name, schema=auto_create_schema, database=database)
            self._insert_feature_rows(conn, table_ref, transformed_pl_df, auto_create_schema)
            return

        target_schema = conn.table(table_name, database=database).schema()
        self._insert_feature_rows(conn, table_ref, transformed_pl_df, target_schema)

    def transform_after_read(
        self,
        conn: SQLBackend,
        table: ibis.Table,
        table_ref: SQLTableRef,
    ) -> ibis.Table:
        schema = table.schema()
        json_columns = self._get_json_columns_for_struct(schema)
        if not json_columns:
            return table

        mutations = {col_name: table[col_name].cast("string") for col_name in json_columns}
        return table.mutate(**mutations)

    def transform_before_write(
        self,
        conn: SQLBackend,
        df: Frame,
        table_ref: SQLTableRef,
    ) -> Frame:
        pl_df = self._maps_to_structs(collect_to_polars(df), table_ref.table_name)
        return nw.from_native(self._encode_struct_columns(pl_df))

    def _get_struct_columns_for_jsonb(self, schema: pl.Schema) -> list[str]:
        if self.auto_cast_struct_for_jsonb:
            return [col_name for col_name, col_dtype in schema.items() if isinstance(col_dtype, pl.Struct)]
        return [
            col_name
            for col_name in _METAXY_STRUCT_COLUMNS
            if col_name in schema and isinstance(schema[col_name], pl.Struct)
        ]

    def _encode_struct_columns(self, pl_df: pl.DataFrame) -> pl.DataFrame:
        struct_columns = self._get_struct_columns_for_jsonb(pl_df.schema)
        if not struct_columns:
            return pl_df

        transforms = [pl.col(col_name).struct.json_encode().alias(col_name) for col_name in struct_columns]
        return pl_df.with_columns(transforms)

    def _build_auto_create_schema(
        self,
        original_pl_df: pl.DataFrame,
        transformed_pl_df: pl.DataFrame,
    ) -> IbisSchema | None:
        import ibis
        import ibis.expr.datatypes as dt

        jsonb_columns = set(self._get_struct_columns_for_jsonb(original_pl_df.schema))
        if not jsonb_columns:
            return None

        inferred_schema = ibis.memtable(transformed_pl_df).schema()
        return ibis.schema(
            {
                col_name: dt.JSON(binary=True) if col_name in jsonb_columns else dtype
                for col_name, dtype in inferred_schema.items()
            }
        )

    def _warn_auto_create_table(self, table_name: str) -> None:
        warnings.warn(
            f"AUTO_CREATE_TABLES is enabled - automatically creating table '{table_name}'. "
            "Do not use in production! "
            "Use proper database migration tools like Alembic for production deployments.",
            UserWarning,
            stacklevel=4,
        )

    def _insert_feature_rows(
        self,
        conn: SQLBackend,
        table_ref: SQLTableRef,
        pl_df: pl.DataFrame,
        target_schema: IbisSchema,
    ) -> None:
        import ibis.expr.datatypes as dt
        from psycopg import sql
        from psycopg.types.json import Json, Jsonb

        json_wrappers = {
            col_name: Jsonb if dtype.binary else Json
            for col_name, dtype in target_schema.items()
            if col_name in pl_df.columns and isinstance(dtype, dt.JSON)
        }
        if not json_wrappers:
            conn.insert(table_ref.table_name, obj=pl_df, database=table_ref.database)  # ty: ignore[invalid-argument-type]
            return

        column_names = list(pl_df.columns)
        rows: list[tuple[Any, ...]] = []
        for row in pl_df.iter_rows(named=True):
            adapted_row: list[Any] = []
            for col_name in column_names:
                value = row[col_name]
                wrapper = json_wrappers.get(col_name)
                if wrapper is None or value is None:
                    adapted_row.append(value)
                    continue

                if isinstance(value, str):
                    adapted_row.append(wrapper(json.loads(value)))
                else:
                    adapted_row.append(wrapper(value))
            rows.append(tuple(adapted_row))

        query = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
            sql.Identifier(*table_ref.table_parts()),
            sql.SQL(", ").join(sql.Identifier(col_name) for col_name in column_names),
            sql.SQL(", ").join(sql.Placeholder() for _ in column_names),
        )
        raw_connection = getattr(conn, "con")
        with raw_connection.cursor() as cursor:
            cursor.executemany(query, rows)

    def _get_json_columns_for_struct(self, ibis_schema: IbisSchema) -> list[str]:
        import ibis.expr.datatypes as dt

        json_columns: list[str] = []
        for col_name, dtype in ibis_schema.items():
            is_metaxy_column = col_name in _METAXY_STRUCT_COLUMNS
            if is_metaxy_column and isinstance(dtype, (dt.JSON, dt.String)):
                json_columns.append(col_name)
            elif self.auto_cast_struct_for_jsonb and isinstance(dtype, dt.JSON):
                json_columns.append(col_name)
        return json_columns

    def _parse_json_to_struct_columns(self, pl_df: pl.DataFrame, json_columns: list[str]) -> pl.DataFrame:
        if not json_columns:
            return pl_df

        for col_name in json_columns:
            if col_name not in pl_df.columns:
                continue
            if isinstance(pl_df.schema[col_name], pl.Struct):
                continue

            col_values = pl_df[col_name]
            non_null_values = col_values.drop_nulls()
            if non_null_values.len() == 0:
                continue

            normalized = non_null_values.cast(pl.Utf8).str.strip_chars()
            is_object_json = normalized.str.starts_with("{") & normalized.str.ends_with("}")
            is_json_null_literal = normalized == "null"

            if not (is_object_json | is_json_null_literal).all():
                continue

            try:
                decoded_col = col_values.str.json_decode(infer_schema_length=None)
            except pl.exceptions.PolarsError:
                continue

            if isinstance(decoded_col.dtype, pl.Struct):
                pl_df = pl_df.with_columns(decoded_col.alias(col_name))

        return pl_df

    def _feature_field_names(self, table_name: str) -> list[str]:
        """Struct field names for the feature backing `table_name`, from the active graph.

        Returns an empty list when the feature cannot be resolved (e.g. no active graph).
        """
        try:
            graph = current_graph()
            # Reverse-lookup: find the feature key whose table_name matches
            matching_key = next(
                (k for k in graph.feature_definitions_by_key if k.table_name == table_name),
                None,
            )
            if matching_key is None:
                return []
            plan = graph._get_feature_plan(matching_key)
        except (KeyError, RuntimeError):
            return []
        return [field_spec.key.to_struct_key() for field_spec in plan.feature.fields]

    def _maps_to_structs(self, pl_df: pl.DataFrame, table_name: str) -> pl.DataFrame:
        """Decompose metaxy Map columns into named Struct columns for JSON encoding.

        PostgreSQL has no native Map type; the field names come from the map keys, falling
        back to the feature's declared fields when a column carries no keys (e.g. empty frames).
        """
        from metaxy.utils._arrow_map import convert_maps_to_structs

        fallback = {col_name: self._feature_field_names(table_name) for col_name in _METAXY_STRUCT_COLUMNS}
        return convert_maps_to_structs(pl_df, list(_METAXY_STRUCT_COLUMNS), fallback_field_names=fallback)

    @staticmethod
    def _structs_to_maps(pl_df: pl.DataFrame) -> pl.DataFrame:
        """Reconstruct metaxy Map columns from the Struct columns decoded from JSON."""
        from metaxy.utils._arrow_map import convert_structs_to_maps

        return convert_structs_to_maps(pl_df, list(_METAXY_STRUCT_COLUMNS))

    def _cast_empty_system_struct_columns(
        self,
        pl_df: pl.DataFrame,
        table_name: str,
        json_columns: list[str],
    ) -> pl.DataFrame:
        is_system_table = table_name.startswith(METAXY_SYSTEM_KEY_PREFIX)
        if pl_df.height != 0 or is_system_table:
            return pl_df

        field_names = self._feature_field_names(table_name)
        if not field_names:
            return pl_df
        expected_struct_dtype = pl.Struct({field_name: pl.String for field_name in field_names})

        casts = []
        for col_name in _METAXY_STRUCT_COLUMNS:
            if col_name not in json_columns or col_name not in pl_df.columns:
                continue
            if isinstance(pl_df.schema[col_name], pl.Struct):
                continue
            casts.append(pl.col(col_name).cast(expected_struct_dtype).alias(col_name))

        if not casts:
            return pl_df

        return pl_df.with_columns(casts)

    def _validate_required_system_struct_columns(
        self,
        pl_df: pl.DataFrame,
        table_name: str,
        json_columns: list[str],
        *,
        require_all_system_columns: bool = False,
    ) -> None:
        if require_all_system_columns:
            required_system_columns = list(_METAXY_STRUCT_COLUMNS)
        else:
            required_system_columns = [col_name for col_name in _METAXY_STRUCT_COLUMNS if col_name in json_columns]
        if require_all_system_columns:
            missing_required_columns = [
                col_name for col_name in required_system_columns if col_name not in pl_df.columns
            ]
            if missing_required_columns:
                missing_columns_csv = ", ".join(sorted(missing_required_columns))
                raise ValueError(
                    "Failed to decode or validate required Metaxy system JSON columns for "
                    f"table '{table_name}': {missing_columns_csv}. "
                    "Required system columns are missing from the result set."
                )

        if pl_df.height == 0:
            return

        required_columns = [col_name for col_name in required_system_columns if col_name in pl_df.columns]

        def _has_no_struct_payload(col_name: str) -> bool:
            col_values = pl_df[col_name]
            non_null_values = col_values.drop_nulls()
            if non_null_values.len() == 0:
                return True
            if pl_df.schema.get(col_name) == pl.String:
                normalized = non_null_values.cast(pl.Utf8).str.strip_chars()
                return bool((normalized == "null").all())
            return False

        if required_columns and all(_has_no_struct_payload(col_name) for col_name in required_columns):
            return

        invalid_columns: list[str] = []

        for col_name in required_columns:
            dtype = pl_df.schema.get(col_name)
            if not isinstance(dtype, pl.Struct):
                invalid_columns.append(col_name)
                continue

            if len(dtype.fields) == 0:
                invalid_columns.append(col_name)

        if invalid_columns:
            invalid_columns_csv = ", ".join(sorted(set(invalid_columns)))
            raise ValueError(
                "Failed to decode or validate required Metaxy system JSON columns for "
                f"table '{table_name}': {invalid_columns_csv}. "
                "Required system columns must contain decodable JSON object payloads."
            )
