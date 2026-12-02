## Compatible Compute Engines

The following compute engines support this storage:

| Compute Engine | IO Handler | Access |
| --- | --- | --- |
| [`ClickHouseEngine`](../compute-engines/databases/clickhouse/index.md) | [`ClickHouseDeltaHandler`][metaxy.ext.clickhouse.handlers.delta.ClickHouseDeltaHandler] | read and write |
| [`DuckDBEngine`](../compute-engines/embedded/duckdb/index.md) | [`DuckDBDeltaReader`][metaxy.ext.duckdb.handlers.delta.DuckDBDeltaReader] | read only |
| [`PolarsEngine`](../compute-engines/embedded/polars/index.md) | [`PolarsDeltaHandler`][metaxy.ext.polars.handlers.delta.PolarsDeltaHandler] | read and write |
