## Compatible Query Engines

The following query engines support this storage:

| Query Engine | IO Handler | Access |
| --- | --- | --- |
| [`DuckDBEngine`](../query-engines/embedded/duckdb/index.md) | [`DuckDBLanceHandler`][metaxy.ext.duckdb.handlers.lance.DuckDBLanceHandler] | read and write |
| [`PolarsEngine`](../query-engines/embedded/polars/index.md) | [`PolarsLanceHandler`][metaxy.ext.polars.handlers.lance.PolarsLanceHandler] | read and write |
