---
title: "Database Metadata Stores"
description: "Metadata stores backed by databases for scalable external compute and versioning."
generated:
  child-pages:
    kind: child-pages
---

# Database-Backed Metadata Stores

These metadata stores provide external compute resources.
The most common example of such stores is databases.
Metaxy delegates all versioning computations and operations to external compute as much as possible (typically the entire [`MetadataStore.resolve_update`][metaxy.MetadataStore.resolve_update] can be executed externally).

## Available Metadata Stores

--8<-- ".generated/integrations/metadata-stores/databases/index/child-pages.md"
