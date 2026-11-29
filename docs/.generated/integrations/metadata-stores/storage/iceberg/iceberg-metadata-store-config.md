::: metaxy.ext.polars.handlers.iceberg.IcebergMetadataStoreConfig
    options:
        heading_level: 3
        show_root_heading: false
        show_source: false
        show_bases: false
        show_signature: false
        members: false


::: metaxy.ext.polars.handlers.iceberg.IcebergMetadataStoreConfig.fallback_stores
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    fallback_stores = []
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    fallback_stores = []
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__FALLBACK_STORES=[]
    ```


::: metaxy.ext.polars.handlers.iceberg.IcebergMetadataStoreConfig.hash_algorithm
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    hash_algorithm = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    hash_algorithm = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__HASH_ALGORITHM=...
    ```


::: metaxy.ext.polars.handlers.iceberg.IcebergMetadataStoreConfig.versioning_engine
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    versioning_engine = "auto"
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    versioning_engine = "auto"
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__VERSIONING_ENGINE=auto
    ```


::: metaxy.ext.polars.handlers.iceberg.IcebergMetadataStoreConfig.warehouse
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    warehouse = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    warehouse = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__WAREHOUSE=...
    ```


::: metaxy.ext.polars.handlers.iceberg.IcebergMetadataStoreConfig.namespace
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    namespace = "metaxy"
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    namespace = "metaxy"
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__NAMESPACE=metaxy
    ```


::: metaxy.ext.polars.handlers.iceberg.IcebergMetadataStoreConfig.catalog_name
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    catalog_name = "metaxy"
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    catalog_name = "metaxy"
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__CATALOG_NAME=metaxy
    ```


::: metaxy.ext.polars.handlers.iceberg.IcebergMetadataStoreConfig.catalog_properties
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    catalog_properties = {}
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    catalog_properties = {}
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__CATALOG_PROPERTIES=...
    ```


::: metaxy.ext.polars.handlers.iceberg.IcebergMetadataStoreConfig.auto_create_namespace
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    auto_create_namespace = true
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    auto_create_namespace = true
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__AUTO_CREATE_NAMESPACE=true
    ```
