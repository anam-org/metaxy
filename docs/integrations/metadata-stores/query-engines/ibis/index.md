---
title: "Ibis Metadata Store"
description: "Ibis-based metadata store for SQL databases."
generated:
  storage-config:
    kind: config
    class: metaxy.ext.ibis.IbisStorage
    path_prefix: stores.dev.storage
    header_level: 3
    show_root_heading: true
---

# Metaxy + Ibis

Metaxy uses [Ibis](https://ibis-project.org/) as a portable dataframe abstraction for SQL-based metadata stores. The [`IbisEngine`][metaxy.ext.ibis.engine.IbisEngine] is the base class for the query engines of all SQL-backed stores. Its [`IbisTableConnector`][metaxy.ext.ibis.connectors.native.IbisTableConnector] reads and writes the tables of the engine's database.

## API Reference

::: metaxy.ext.ibis.engine
    options:
      members: false
      show_root_heading: true
      heading_level: 2

::: metaxy.ext.ibis.engine.IbisEngine
    options:
      members: false
      heading_level: 3

--8<-- ".generated/integrations/metadata-stores/query-engines/ibis/index/storage-config.md"
