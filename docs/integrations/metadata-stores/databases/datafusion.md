---
title: "Apache DataFusion Compute Engine"
description: "How to use Apache DataFusion with a Metaxy metadata store."
---

# Metaxy + Apache DataFusion

Use [Apache DataFusion](https://datafusion.apache.org/) to run metadata queries and versioning through Ibis.

```shell
pip install 'metaxy[datafusion]'
```

```python
import metaxy as mx
from metaxy.ext.datafusion import DataFusionEngine

store = mx.MetadataStore(engine=DataFusionEngine(), auto_create_tables=True)
```

xxHash64 is the default hash algorithm.

Native tables live in memory for the lifetime of the engine's DataFusion session. Pass an existing `datafusion.SessionContext` to share registered tables with other DataFusion code.

`MetadataStore.delete()` supports soft deletion for native DataFusion tables. Requests for hard deletion raise `NotImplementedError`.

## Delta Lake storage

Install `metaxy[datafusion-delta]` and pass a Delta Lake storage configuration to persist metadata while running queries and versioning in DataFusion. The DataFusion major version must match the one supported by your `deltalake` release. For example, `deltalake` 1.7 uses DataFusion 55.

```python
from metaxy.ext.polars.handlers.delta import DeltaStorageConfig

store = mx.MetadataStore(engine=DataFusionEngine(), storage=DeltaStorageConfig(location="metadata"))
```

With Delta Lake as primary storage, `MetadataStore.delete(..., soft=False)` commits the deletion to the Delta transaction log.
