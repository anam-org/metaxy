---
title: "Apache DataFusion Compute Engine"
description: "How to use Apache DataFusion with a Metaxy metadata store."
---

# Metaxy + Apache DataFusion

Use [Apache DataFusion](https://datafusion.apache.org/) 55.x to run metadata queries and versioning.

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

    The engine computes seed-zero xxHash64 in a Python UDF that hashes each Arrow batch with Polars. This is slower than a native hash function.

Native tables live in memory for the lifetime of the engine's DataFusion session. Pass an existing `datafusion.SessionContext` to share registered tables with other DataFusion code.

Custom I/O handlers receive the `datafusion.SessionContext` directly.

Metaxy extracts values from Map columns in its lazy DataFusion plans. This works with the published `narwhals-datafusion` 0.2.0 release.

`MetadataStore.delete()` supports soft deletion for native DataFusion tables. Requests for hard deletion raise `NotImplementedError`.
