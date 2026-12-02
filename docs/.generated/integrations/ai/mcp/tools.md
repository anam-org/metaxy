### `get_config`

Get the current Metaxy configuration as JSON.

**Returns:**

The full Metaxy configuration serialized as JSON, including all
settings like project, store, entrypoints, stores, etc.

### `get_feature`

Get the complete specification for a feature.

**Parameters:**

| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `feature_key` | `str` | Yes | — |  |

### `get_metadata`

Query metadata for a feature from a store.

**Parameters:**

| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `feature_key` | `str` | Yes | — |  |
| `store_name` | `str` | Yes | — |  |
| `columns` | `list[str] | None` | No | `None` |  |
| `filters` | `list[str] | None` | No | `None` |  |
| `with_feature_history` | `bool` | No | `False` |  |
| `with_sample_history` | `bool` | No | `False` |  |
| `include_soft_deleted` | `bool` | No | `False` |  |
| `allow_fallback` | `bool` | No | `True` |  |
| `sort_by` | `list[str] | None` | No | `None` |  |
| `descending` | `bool | list[bool]` | No | `False` |  |
| `limit` | `int` | No | `50` |  |

### `get_store`

Get display information for a metadata store.

**Parameters:**

| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `store_name` | `str` | Yes | — |  |

### `list_features`

List all registered features with their metadata.

Matches the output format of `mx list features --format json`.

**Parameters:**

| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `project` | `str | None` | No | `None` |  |
| `verbose` | `bool` | No | `False` |  |

### `list_stores`

List all configured metadata stores.

**Returns:**

List of dictionaries with the 'name' of each store and the import paths of its
'engine' and primary 'storage' ('storage' is None when the engine's native storage is used)
