---
title: "Ibis Metadata Store"
description: "Ibis-based metadata store for SQL databases."
---

# Metaxy + Ibis

Metaxy uses [Ibis](https://ibis-project.org/) as a portable dataframe abstraction for SQL-based metadata stores. The [`IbisComputeEngine`][metaxy.ext.ibis.engine.IbisComputeEngine] is the base class for the compute engines of all SQL-backed stores. Its [IO handler](./io-handlers.md) reads and writes the tables of the engine's database.

::: metaxy.ext.ibis.engine
    options:
      members: false
      show_root_heading: true
      heading_level: 2

::: metaxy.ext.ibis.engine.IbisComputeEngine
    options:
      members: false
      heading_level: 3
