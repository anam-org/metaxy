---
title: "Aggregation Example"
description: "Example of many-to-one aggregation relationships."
generated:
  source-link:
    kind: example-source-link
    example: aggregation
  graph:
    kind: example-graph
    example: aggregation
    scenario: Initial pipeline run
    direction: LR
  pipeline:
    kind: example-file
    example: aggregation
    path: pipeline.py
  run-pipeline:
    kind: example-output
    example: aggregation
    scenario: Initial pipeline run
    step: run_pipeline
  output:
    kind: example-output
    example: aggregation
    scenario: Idempotent rerun
  01-update-audio-provenance:
    kind: example-patch
    example: aggregation
    path: patches/01_update_audio_provenance.patch
  output-2:
    kind: example-output
    example: aggregation
    scenario: Update one audio - only affected speaker recomputed
  02-add-audio:
    kind: example-patch
    example: aggregation
    path: patches/02_add_audio.patch
  output-3:
    kind: example-output
    example: aggregation
    scenario: Add new audio - only affected speaker recomputed
---

# Aggregation

## Overview

--8<-- ".generated/examples/aggregation/source-link.md"

This example demonstrates how to implement aggregation (`N:1`) relationships with Metaxy.
In such relationships multiple parent samples produce a single child sample.

These relationships can be modeled with [LineageRelationship.aggregation][metaxy.models.lineage.LineageRelationship.aggregation] lineage type.

We will use a speaker embedding pipeline as an example, where multiple audio recordings from the same speaker are aggregated to compute a single speaker embedding.

## The Pipeline

Let's define a pipeline with two features:

--8<-- ".generated/examples/aggregation/graph.md"

### Defining features: `"audio"`

Each audio recording has an `audio_id` (unique identifier) and a `speaker_id` (which speaker it belongs to). Multiple audio recordings can belong to the same speaker.

<!-- dprint-ignore-start -->
```python title="src/example_aggregation/features.py"
--8<-- "example-aggregation/src/example_aggregation/features.py:1:18"
```
<!-- dprint-ignore-end -->

### Defining features: `"speaker/embedding"`

`"speaker/embedding"` aggregates all audio recordings from a speaker into a single embedding. The key configuration is the `lineage` parameter which tells Metaxy that multiple `"audio"` records with the same `speaker_id` are aggregated into one `"speaker/embedding"`.

<!-- dprint-ignore-start -->
```python title="src/example_aggregation/features.py" hl_lines="6-11"
--8<-- "example-aggregation/src/example_aggregation/features.py:20:45"
```
<!-- dprint-ignore-end -->

The `LineageRelationship.aggregation(on=["speaker_id"])` declaration is the key part. It tells Metaxy:

1. Multiple `"audio"` rows are aggregated into one `"speaker/embedding"` row
2. The aggregation is keyed on `speaker_id` - all audio with the same speaker_id contributes to one embedding
3. When **any** audio for a speaker changes, the aggregated provenance changes, triggering recomputation of that speaker's embedding

## Getting Started

Install the example's dependencies:

```shell
uv sync
```

## Walkthrough

Here is the pipeline code that processes audio and computes speaker embeddings:

--8<-- ".generated/examples/aggregation/pipeline.md"

### Step 1: Initial Run

Run the pipeline to create audio recordings and speaker embeddings:

--8<-- ".generated/examples/aggregation/run-pipeline.md"

All features have been materialized:

- 4 audio recordings (2 per speaker)
- 2 speaker embeddings (one per speaker)

### Step 2: Verify Idempotency

Run the pipeline again without any changes:

--8<-- ".generated/examples/aggregation/output.md"

Nothing needs recomputation - the system correctly detects no changes.

### Step 3: Update One Audio Recording

Now let's update the provenance of audio `a1` (belonging to speaker `s1`):

--8<-- ".generated/examples/aggregation/01-update-audio-provenance.md"

This represents a change to one audio recording (perhaps it was re-processed or updated).

### Step 4: Observe Selective Recomputation

Run the pipeline again after the audio change:

--8<-- ".generated/examples/aggregation/output-2.md"

**Key observation:**

- Only speaker `s1`'s embedding is recomputed (because audio `a1` belongs to `s1`)
- Speaker `s2`'s embedding is **not** recomputed (none of their audio changed)

This demonstrates that Metaxy correctly tracks aggregation lineage - when any audio for a speaker changes, only that speaker's embedding needs recomputation.

### Step 5: Add New Audio

Now let's add a new audio recording for speaker `s1`:

--8<-- ".generated/examples/aggregation/02-add-audio.md"

### Step 6: Observe Aggregation Update

Run the pipeline again:

--8<-- ".generated/examples/aggregation/output-3.md"

**Key observation:**

- Only speaker `s1`'s embedding is recomputed (the new audio belongs to `s1`)
- Speaker `s1` now has 3 audio recordings (up from 2)
- Speaker `s2` remains unchanged

## How It Works

Metaxy uses window functions to compute aggregated provenance without reducing rows. When resolving updates for `"speaker/embedding"`:

1. All audio rows for the same speaker get identical aggregated provenance values
2. The aggregated provenance is computed from the individual audio provenances
3. When any audio for a speaker changes, the aggregated provenance changes
4. This triggers recomputation of only the affected speaker's embedding

## Conclusion

Metaxy provides a convenient API for modeling aggregation relationships: [LineageRelationship.aggregation][metaxy.models.lineage.LineageRelationship.aggregation]. Other Metaxy features continue to seamlessly work with aggregation relationships.

## Related Materials

Learn more about:

- [Features and Fields](../guide/concepts/definitions/features.md)
- [Relationships](/guide/concepts/definitions/relationship.md)
- [One-to-Many Expansion](./expansion.md) (the inverse relationship)
