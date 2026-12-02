---
title: "Apache DataFusion Compute Engine"
description: "How to use Apache DataFusion with a Metaxy metadata store."
generated:
  storages:
    kind: engine-storages
    engine: metaxy.ext.datafusion.engine.DataFusionEngine
---

# Metaxy + Apache DataFusion

!!! warning "Experimental"

    This functionality is experimental.

Use [Apache DataFusion](https://datafusion.apache.org/) to run metadata queries and versioning through Ibis.

```shell
pip install 'metaxy[datafusion]'
```

```python
import metaxy as mx
from metaxy.ext.datafusion import DataFusionEngine

store = mx.MetadataStore(engine=DataFusionEngine(), auto_create_tables=True)
```

xxHash64 is the default hash algorithm. It produces the same hashes as the Polars engine.

!!! warning "xxHash64 runs in Python"

    DataFusion has no built-in xxHash64 function that uses the same seed as Metaxy. The engine computes xxHash64 in a Python UDF that hashes each Arrow batch with Polars. This is slower than a native hash function. Pass `hash_algorithm=mx.HashAlgorithm.MD5` to `MetadataStore` to hash natively in DataFusion.

Native tables live in memory for the lifetime of the engine's DataFusion session. Pass an existing `datafusion.SessionContext` to share registered tables with other DataFusion code.

`MetadataStore.delete()` supports soft deletion for native DataFusion tables. Requests for hard deletion raise `NotImplementedError`.

--8<-- ".generated/integrations/metadata-stores/compute-engines/embedded/datafusion/index/storages.md"

## API Reference

<!-- dprint-ignore-start -->
::: metaxy.ext.datafusion
    options:
      members: false
      show_root_heading: true
      heading_level: 2

::: metaxy.ext.datafusion.engine.DataFusionEngine
    options:
      members: false
      heading_level: 3

::: metaxy.ext.datafusion.handlers.native.DataFusionTableHandler
    options:
      members: false
      heading_level: 3
<!-- dprint-ignore-end -->

## Configuration

The engine is configured under `engine` in the store configuration:

```toml title="metaxy.toml"
[stores.dev]
auto_create_tables = true

[stores.dev.engine]
type = "metaxy.ext.datafusion.DataFusionEngine"
```

See the [configuration reference](../../../../../reference/configuration.md) for the other store options.
