::: metaxy.StoreConfig
    options:
        heading_level: 3
        show_root_heading: false
        show_source: false
        show_bases: false
        show_signature: false
        members: false


::: metaxy.StoreConfig.engine
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


::: metaxy.StoreConfig.connectors
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


::: metaxy.StoreConfig.storage
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


::: metaxy.StoreConfig.fallback_storage
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


::: metaxy.StoreConfig.fallback_stores
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev]
    fallback_stores = []
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev]
    fallback_stores = []
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__FALLBACK_STORES=[]
    ```


::: metaxy.StoreConfig.hash_algorithm
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev]
    hash_algorithm = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev]
    hash_algorithm = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__HASH_ALGORITHM=...
    ```


::: metaxy.StoreConfig.versioning_engine
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev]
    versioning_engine = "auto"
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev]
    versioning_engine = "auto"
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__VERSIONING_ENGINE=auto
    ```


::: metaxy.StoreConfig.auto_create_tables
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev]
    auto_create_tables = false
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev]
    auto_create_tables = false
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__AUTO_CREATE_TABLES=...
    ```
