---
title: "Ibis Metadata Store"
description: "Ibis-based metadata store for SQL databases."
---

# Metaxy + Ibis

Metaxy uses [Ibis](https://ibis-project.org/) as a portable dataframe abstraction for SQL-based metadata stores. The [`IbisComputeEngine`][metaxy.ext.ibis.engine.IbisComputeEngine] is the base class for the compute engines of all SQL-backed stores.

## Apache DataFusion

Install the `datafusion` extra to run versioning and queries in [Apache DataFusion](https://datafusion.apache.org/).

```shell
pip install 'metaxy[datafusion]'
```

```python
import metaxy as mx
from metaxy.ext.datafusion import DataFusionEngine

store = mx.MetadataStore(engine=DataFusionEngine(), auto_create_tables=True)
```

The engine uses MD5 for versioning. Its native tables are in memory and live for the lifetime of the engine's DataFusion session context. You can pass an existing `datafusion.SessionContext` to share registered tables with other DataFusion code.

`MetadataStore.delete()` supports soft deletion for native DataFusion tables. Requests for hard deletion raise `NotImplementedError`.

::: metaxy.ext.ibis.engine
    options:
      members: false
      show_root_heading: true
      heading_level: 2

::: metaxy.ext.ibis.engine.IbisComputeEngine
    options:
      members: false
      heading_level: 3
