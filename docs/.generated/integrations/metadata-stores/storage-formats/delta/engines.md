## Compatible Query Engines

The following query engines support this storage:

| Query Engine | Connector | Access |
| --- | --- | --- |
| [`ClickHouseEngine`](../query-engines/databases/clickhouse/index.md) | [`ClickHouseDeltaConnector`][metaxy.ext.clickhouse.connectors.delta.ClickHouseDeltaConnector] | read and write |
| [`DuckDBEngine`](../query-engines/embedded/duckdb/index.md) | [`DuckDBDeltaReadOnlyConnector`][metaxy.ext.duckdb.connectors.delta.DuckDBDeltaReadOnlyConnector] | read only |
| [`PolarsEngine`](../query-engines/embedded/polars/index.md) | [`PolarsDeltaConnector`][metaxy.ext.polars.connectors.delta.PolarsDeltaConnector] | read and write |
