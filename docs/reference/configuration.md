---
title: "Configuration Reference"
description: "Configuration options for Metaxy."
generated:
  metaxy-config:
    kind: config
    class: metaxy.config.MetaxyConfig
    header_level: 3
    exclude_fields: theme
  store-config:
    kind: config
    class: metaxy.StoreConfig
    header_level: 3
    path_prefix: stores.dev
---

# Configuration

## Configuring Metaxy

Metaxy can be configured using TOML configuration files, environment variables, or programmatically.

Either TOML-based or environment-based configuration is **required** to use the [Metaxy CLI](/reference/cli.md).

!!! example

    ```toml title="metaxy.toml"
    project = "my_package"

    [stores.dev.engine]
    type = "metaxy.ext.polars.engine.PolarsComputeEngine"

    [stores.dev.storage]
    type = "metaxy.ext.polars.handlers.delta.DeltaStorageConfig"
    location = "${HOME}/.metaxy/metadata"
    ```

### Configuration Priority

When the same setting is defined in multiple places, Metaxy uses the following priority order (highest to lowest):

1. **Explicit arguments** - Values passed directly to `MetaxyConfig()`
2. **Environment variables** - Values from `METAXY_*` environment variables
3. **Configuration files** - Values from `metaxy.toml` or `pyproject.toml`

### Config Discovery

Configuration files are discovered automatically by searching in the current or parent directories. `metaxy.toml` takes precedence over `pyproject.toml`.

### Templating Environment Variables

Metaxy supports templating environment variables in configuration files using the `${VARIABLE_NAME}` syntax.

!!! example

    ```toml {title="metaxy.toml"}
    [stores.branch.storage]
    type = "metaxy.ext.polars.handlers.delta.DeltaStorageConfig"
    location = "s3://my-bucket/${BRANCH_NAME}"
    ```

### Configuration Inheritance

A configuration file can inherit settings from another file using the [`extend`](#metaxy.config.MetaxyConfig.extend) field. This is especially useful in monorepos: a shared `metaxy.toml` can define stores, plugins, and other common settings.

```toml title="metaxy.toml"
project = "my_project"
extend = "../base.toml"
```

The `extend` path can be either relative to the file that contains it or an absolute path.

When a child config extends a parent, scalar fields are replaced, dictionary fields are shallow-merged, and array fields are extended.

## Configuration Options

--8<-- ".generated/reference/configuration/metaxy-config.md"

---

The [`stores`](#metaxy.config.MetaxyConfig.stores) field configures metadata store backends. This is a mapping of store names to their configurations. The [default store](#metaxy.config.MetaxyConfig.store) is named `"dev"`.

Each store has a compute engine and, optionally, IO handlers and storages. Each of them is a [`ComponentConfig`][metaxy.ComponentConfig]: its `type` is the import path of the class, and the other keys are passed to the class constructor. Environment variables can set these keys too, for example `METAXY_STORES__DEV__STORAGE__LOCATION`.

--8<-- ".generated/reference/configuration/store-config.md"
