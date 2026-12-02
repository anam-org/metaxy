# Configuration

See full documentation: https://docs.metaxy.io/stable/reference/configuration/

## TOML Configuration

```toml
# metaxy.toml

# Default store to use
store = "dev"

# Feature discovery paths
entrypoints = ["src/my_project/features"]

# Auto-create tables (global setting, not recommended for production)
# auto_create_tables = true

# Development store
[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsComputeEngine"

[stores.dev.storage]
type = "metaxy.ext.polars.handlers.delta.DeltaStorageConfig"
location = "${HOME}/.metaxy/metadata"

# Production store with S3
[stores.prod.engine]
type = "metaxy.ext.polars.engine.PolarsComputeEngine"

[stores.prod.storage]
type = "metaxy.ext.polars.handlers.delta.DeltaStorageConfig"
location = "s3://my-bucket/metadata"
```

## pyproject.toml

```toml
[tool.metaxy]
store = "dev"
entrypoints = ["src/my_project/features"]

[tool.metaxy.stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsComputeEngine"

[tool.metaxy.stores.dev.storage]
type = "metaxy.ext.polars.handlers.delta.DeltaStorageConfig"
location = "/tmp/metaxy/metadata"
```

## Environment Variable Templating

```toml
[stores.branch.engine]
type = "metaxy.ext.polars.engine.PolarsComputeEngine"

[stores.branch.storage]
type = "metaxy.ext.polars.handlers.delta.DeltaStorageConfig"
location = "s3://my-bucket/${BRANCH_NAME}/metadata"
```

## Config Inheritance (for Monorepos)

```toml
# base.toml (shared store definitions)
[stores.dev.engine]
type = "metaxy.ext.duckdb.engine.DuckDBEngine"
database = "${HOME}/.metaxy/shared.duckdb"
```

```toml
# project_a/metaxy.toml
project = "project_a"
extend = "../base.toml"
```

```toml
# project_b/metaxy.toml
project = "project_b"
extend = "../base.toml"
```

## Initialize from Config

```python
import metaxy as mx

config = mx.init()  # Load from metaxy.toml or pyproject.toml
store = config.get_store("dev")
```

## Programmatic Configuration

```python
import metaxy as mx

with mx.MetaxyConfig(
    stores={"dev": mx.StoreConfig(
        engine={"type": "metaxy.ext.polars.engine.PolarsComputeEngine"},
        storage={"type": "metaxy.ext.polars.handlers.delta.DeltaStorageConfig", "location": "/tmp/metaxy"},
    )}
).use() as config:
    store = config.get_store("dev")
```
