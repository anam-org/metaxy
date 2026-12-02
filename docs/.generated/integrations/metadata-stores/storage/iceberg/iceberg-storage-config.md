::: metaxy.ext.polars.handlers.iceberg.IcebergStorageConfig
    options:
        heading_level: 3
        show_root_heading: false
        show_source: false
        show_bases: false
        show_signature: false
        members: false


::: metaxy.ext.polars.handlers.iceberg.IcebergStorageConfig.location
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage]
    location = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage]
    location = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__LOCATION=...
    ```


::: metaxy.ext.polars.handlers.iceberg.IcebergStorageConfig.namespace
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage]
    namespace = "metaxy"
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage]
    namespace = "metaxy"
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__NAMESPACE=metaxy
    ```


::: metaxy.ext.polars.handlers.iceberg.IcebergStorageConfig.catalog_name
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage]
    catalog_name = "metaxy"
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage]
    catalog_name = "metaxy"
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__CATALOG_NAME=metaxy
    ```


::: metaxy.ext.polars.handlers.iceberg.IcebergStorageConfig.catalog_properties
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage]
    catalog_properties = {}
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage]
    catalog_properties = {}
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__CATALOG_PROPERTIES=...
    ```


::: metaxy.ext.polars.handlers.iceberg.IcebergStorageConfig.auto_create_namespace
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage]
    auto_create_namespace = true
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage]
    auto_create_namespace = true
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__AUTO_CREATE_NAMESPACE=true
    ```
