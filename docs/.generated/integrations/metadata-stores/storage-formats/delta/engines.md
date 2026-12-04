## Compatible Query Engines

The following query engines support this storage:

| Query Engine | IO Handler | Access |
| --- | --- | --- |
| [`ClickHouseEngine`](../query-engines/databases/clickhouse/index.md) | [`ClickHouseDeltaHandler`][metaxy.ext.clickhouse.handlers.delta.ClickHouseDeltaHandler] | read and write |
| [`DuckDBEngine`](../query-engines/embedded/duckdb/index.md) | [`DuckDBDeltaReader`][metaxy.ext.duckdb.handlers.delta.DuckDBDeltaReader] | read only |
| [`PolarsEngine`](../query-engines/embedded/polars/index.md) | [`PolarsDeltaHandler`][metaxy.ext.polars.handlers.delta.PolarsDeltaHandler] | read and write |
