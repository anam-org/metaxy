---
title: "Embedded Query Engines"
description: "Query engines that run in the Python process and read and write external storage."
generated:
  child-pages:
    kind: child-pages
---

# Embedded Query Engines

Embedded query engines run the versioning computations in the Python process. They need no infrastructure, and they can read and write external [storage formats](../../storage-formats/index.md) such as Delta Lake or Lance datasets in an object store. This makes them a good choice for local development, tests and branch deployments, and for metadata that lives in open storage formats.

## Available Engines

--8<-- ".generated/integrations/metadata-stores/query-engines/embedded/index/child-pages.md"
