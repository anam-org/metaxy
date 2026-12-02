---
title: "Lineage Relationships"
description: "Lineage relationships between features."
---

# Lineage Relationships

Metaxy supports a few common mappings from parent to child samples out of the box. These include:

- `1:1` mapping with [`LineageRelationship.identity`][metaxy.models.lineage.LineageRelationship.identity] (the default one)

- `1:N` mapping with [`LineageRelationship.expansion`][metaxy.models.lineage.LineageRelationship.expansion]

- `N:1` mapping with [`LineageRelationship.aggregation`][metaxy.models.lineage.LineageRelationship.aggregation]

!!! tip

    Always use these classmethods to create instances of lineage relationships.
    They use Pydantic's discriminated unions under the hood to ensure correct type construction.

## Aggregation increments

By default, aggregation lineage keeps the existing upstream rows and selected payload columns.
Set `reduce_aggregation_rows = true` in `metaxy.toml`, or pass
`reduce_aggregation_rows=True` to `resolve_update`, to enable the lower-memory strategy.
Pass `reduce_aggregation_rows=False` to override a global opt-in for one call.

With row reduction enabled, an aggregation dependency produces one row per downstream sample. Metaxy combines the provenance of all upstream rows in a group into one hash, so the increment contains one row per group.

The increment holds the group columns and the Metaxy columns. The group columns are the columns in the aggregation `on` list. Put an attribute that has one value per group, such as a dataset name, in `on`. Then it is a column of the increment, and you can also use it in `global_filters`. Other upstream columns are not in the increment.

To compute the aggregate, read the upstream rows of the changed groups from the store:

<!-- skip next -->

```py
increment = store.resolve_update(SpeakerEmbedding, reduce_aggregation_rows=True)
speakers = increment.new["speaker_id"].to_list()
recordings = store.read(Audio, filters=[nw.col("speaker_id").is_in(speakers)])
```

!!! tip

    You do not have to select the upstream ID columns of an aggregation dependency to order the rows of a group. Metaxy selects them for the provenance computation. `select` does not change the feature version.

In this mode, each aggregation dependency is reduced to one row per group before Metaxy joins the dependencies. So several aggregation dependencies do not multiply the number of rows.

## Examples

- [1:N expansion](/examples/expansion.md)
- [N:1 aggregation](/examples/aggregation.md)
