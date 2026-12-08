---
title: "Broadcast"
description: "Track document title changes in a page-level search index."
---

# Broadcasting a document title to its pages

A search index stores one entry per page. Each entry contains the page text and the document title so a search can match either. The *grain* of the index is what one row represents, in this case one page identified by `(doc_id, page_no)`. A document title has a different grain: one row per `doc_id`.

The page text feature supplies the page IDs. Declare the title as a broadcast dependency so each page also tracks the version of its document's title:

```python
import metaxy as mx

page_index = mx.FeatureSpec(
    key="page_index",
    id_columns=["doc_id", "page_no"],
    deps=[
        mx.FeatureDep(feature="page_text"),
        mx.FeatureDep(
            feature="document_title",
            lineage=mx.LineageRelationship.broadcast(on=["doc_id"]),
        ),
    ],
)
```

Suppose document A has two pages and document B has one. After the first indexing run, each of these changes has a different effect on the next call to `resolve_update`:

| Change | Index entries to recompute |
| --- | --- |
| Edit the text of A, page 2 | A, page 2 |
| Rename document A | A, pages 1 and 2 |
| Add page 3 to document B | B, page 3 (new entry) |

If the index instead stored one entry per document combining the text of all its pages, the page text dependency would use [aggregation](./aggregation.md).

At least one non-broadcast dependency must supply the page rows for automatic lookup and provenance
tracking. If every dependency is broadcast, `resolve_update` requires `samples` with the child IDs
and precomputed `metaxy_provenance_by_field`. In that mode Metaxy does not read the upstream
tables. The caller must incorporate any changes to those tables into the supplied provenance.
