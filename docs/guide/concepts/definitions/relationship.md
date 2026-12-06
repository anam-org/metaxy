---
title: "Lineage Relationships"
description: "Lineage relationships between features."
---

# Lineage Relationships

Metaxy supports a few common mappings from parent to child samples out of the box. These include:

- `1:1` mapping with [`LineageRelationship.identity`][metaxy.models.lineage.LineageRelationship.identity] (the default one)

- `1:N` mapping with [`LineageRelationship.expansion`][metaxy.models.lineage.LineageRelationship.expansion]

- `N:1` mapping with [`LineageRelationship.aggregation`][metaxy.models.lineage.LineageRelationship.aggregation]

- `N:1` lookup with [`LineageRelationship.broadcast`][metaxy.models.lineage.LineageRelationship.broadcast], where each child keeps its own ID and shares parent metadata with other children that match the lookup key.

!!! tip

    Always use these classmethods to create instances of lineage relationships.
    They use Pydantic's discriminated unions under the hood to ensure correct type construction.

## Examples

- [1:N expansion](/examples/expansion.md)
- [N:1 aggregation](/examples/aggregation.md)
- [Broadcasting a document title to its pages](/examples/broadcast.md)
