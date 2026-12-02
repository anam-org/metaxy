## Compatible Compute Engines

The following compute engines can read and write this storage:

| Compute Engine | IO Handler |
| --- | --- |
| [`DuckDBEngine`](../compute-engines/embedded/duckdb/index.md) | [`DuckDBLanceHandler`][metaxy.ext.duckdb.handlers.lance.DuckDBLanceHandler] |
| [`PolarsComputeEngine`](../compute-engines/embedded/polars/index.md) | [`LanceDBHandler`][metaxy.ext.polars.handlers.lancedb.LanceDBHandler] |
