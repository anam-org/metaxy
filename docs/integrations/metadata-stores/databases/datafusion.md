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

MD5 is the default hash algorithm. Set `hash_algorithm=mx.HashAlgorithm.XXHASH64` on the store to use xxHash64.

Native tables live in memory for the lifetime of the engine's DataFusion session. Pass an existing `datafusion.SessionContext` to share registered tables with other DataFusion code.

`MetadataStore.delete()` supports soft deletion for native DataFusion tables. Requests for hard deletion raise `NotImplementedError`.
