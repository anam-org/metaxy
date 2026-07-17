---
title: "Concepts"
description: "Core concepts and abstractions in Metaxy."
---

# Concepts

Metaxy is built around a few core ideas that work together to solve the problem of incremental processing in multimodal pipelines.

**Feature definitions** declare what data you have and how it depends on other data. Metaxy builds a **feature graph** from these definitions and uses it to track **versions** at the sample level. When upstream data changes, Metaxy identifies exactly which downstream samples need recomputation and resolves an **incremental update**. Feature versions are persisted in a **metadata store**. Feature definitions may define custom **metadata columns** (such as file path, size, etc.) which are stored alongside the versioning information.

## Core Concepts

<div class="grid cards" markdown>

-   :material-database-outline: **[Metadata Stores](metadata-stores.md)**

    ---

    Unified interface for storing and retrieving metadata across different storage backends.

-   :material-file-tree-outline: **[Feature Definitions](./definitions/features.md)**

    ---

    Declarative specifications that define your data schema, dependencies, and versioning.

-   :material-tag-multiple-outline: **[Versioning](versioning.md)**

    ---

    Sample-level version tracking that detects changes and determines what needs recomputation.

-   :material-magnify: **[Feature Discovery](projects.md#feature-discovery)**

    ---

    Automatic registration and graph building from feature definitions in your codebase.

</div>

## Dependencies and Lineage

<div class="grid cards" markdown>

-   :material-source-branch: **[Lineage Relationship](./definitions/relationship.md)**

    ---

    How features relate to upstream dependencies: one-to-one, one-to-many, or many-to-one.

-   :material-help-circle-outline: **[Optional Dependencies](./definitions/optional-dependencies.md)**

    ---

    Handle missing upstream data gracefully without blocking downstream processing.

-   :material-filter-outline: **[Filters](filters.md)**

    ---

    Select subsets of samples for processing based on metadata column conditions.

-   :material-link-variant: **[Metadata Queries](metadata-queries.md)**

    ---

    Address a feature's metadata by key, version, and filters in a single string.

</div>

## Advanced Topics

<div class="grid cards" markdown>

-   :material-delete-outline: **[Deletions](metadata-stores.md#deleting-metadata)**

    ---

    Propagating sample deletions through the feature graph correctly.

-   :material-table-column: **[System Columns](../../reference/system-columns.md)**

    ---

    Reserved columns used internally for versioning and deduplication.

-   :material-test-tube: **[Testing](./lifecycle/testing.md)**

    ---

    Patterns and utilities for testing features in isolation.

</div>
