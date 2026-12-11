---
title: "PostgreSQL Connectors"
description: "API reference of the connectors of the PostgreSQL query engine."
generated:
  connector-config:
    kind: config
    class: metaxy.ext.postgresql.connectors.native.PostgreSQLTableConnector
    path_prefix: stores.dev.connectors
    header_level: 2
---

# PostgreSQL Connectors

A [connector][metaxy.metadata_store.connector.Connector] reads and writes one kind of storage through the connection of a query engine. The engine registers the connectors below by default. To configure one, add it to the `connectors` of the store, which are tried before the default ones. Learn more about connectors in [Implementing a Custom Metadata Store](../../../../../examples/custom-metadata-store.md).

<!-- dprint-ignore-start -->
--8<-- ".generated/integrations/metadata-stores/query-engines/databases/postgresql/connectors/connector-config.md"
<!-- dprint-ignore-end -->
