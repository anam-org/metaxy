## Supported Storage Formats

Besides its native storage, the engine reads and writes the following external storages with its default [IO handlers](./io-handlers.md):

| Storage | IO Handler |
| --- | --- |
| [`DeltaStorageConfig`](../../../storage-formats/delta.md) | [`ClickHouseDeltaHandler`][metaxy.ext.clickhouse.handlers.delta.ClickHouseDeltaHandler] |
