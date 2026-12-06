---
title: "Lineage Relationships"
description: "Lineage relationships between features."
---

# Lineage Relationships

Metaxy supports a few common mappings from parent to child samples out of the box. These include:

- `1:1` mapping with [`LineageRelationship.identity`][metaxy.models.lineage.LineageRelationship.identity] (the default one)

- `1:N` mapping with [`LineageRelationship.expansion`][metaxy.models.lineage.LineageRelationship.expansion]

- `N:1` mapping with [`LineageRelationship.aggregation`][metaxy.models.lineage.LineageRelationship.aggregation]

- `N:1` lookup with [`LineageRelationship.broadcast`][metaxy.models.lineage.LineageRelationship.broadcast], which preserves the child grain

Use `broadcast(on=...)` when a parent supplies metadata to child rows that share lookup keys. The `on` columns must be a non-empty subset of the parent's ID columns after renames, and must be present in the other dependencies' shared input IDs. When `on` is a strict subset of the parent IDs, Metaxy aggregates the parent's field versions by `on` before joining it to the child rows.

Each broadcast dependency leaves the child grain unchanged. When all dependencies are broadcast lookups, Metaxy uses the feature's own ID columns as its input IDs. The caller must pass rows and field versions with `samples` to `resolve_update`; without samples, Metaxy raises an error because the lookups do not provide child rows.

```python
mx.FeatureDep(
    feature="document",
    lineage=mx.LineageRelationship.broadcast(on=["doc_id"]),
)
```

!!! tip

    Always use these classmethods to create instances of lineage relationships.
    They use Pydantic's discriminated unions under the hood to ensure correct type construction.

## Examples

- [1:N expansion](/examples/expansion.md)
- [N:1 aggregation](/examples/aggregation.md)
