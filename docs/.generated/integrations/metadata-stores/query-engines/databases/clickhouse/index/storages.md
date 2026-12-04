## Supported Storage Formats

Besides its native storage, the engine supports the following external storages with its default [IO handlers](./io-handlers.md):

| Storage | IO Handler | Access |
| --- | --- | --- |
| [`DeltaStorageConfig`](../../../storage-formats/delta.md) | [`ClickHouseDeltaHandler`][metaxy.ext.clickhouse.handlers.delta.ClickHouseDeltaHandler] | read and write |
