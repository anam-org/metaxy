::: metaxy.ext.duckdb.DuckDBMetadataStoreConfig
    options:
        heading_level: 2
        show_root_heading: false
        show_source: false
        show_bases: false
        show_signature: false
        members: false


::: metaxy.ext.duckdb.DuckDBMetadataStoreConfig.fallback_stores
    options:
        heading_level: 3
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


::: metaxy.ext.duckdb.DuckDBMetadataStoreConfig.hash_algorithm
    options:
        heading_level: 3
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


::: metaxy.ext.duckdb.DuckDBMetadataStoreConfig.versioning_engine
    options:
        heading_level: 3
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


::: metaxy.ext.duckdb.DuckDBMetadataStoreConfig.connection_string
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    connection_string = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    connection_string = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__CONNECTION_STRING=...
    ```


::: metaxy.ext.duckdb.DuckDBMetadataStoreConfig.connection_params
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    connection_params = {}
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    connection_params = {}
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__CONNECTION_PARAMS=...
    ```


::: metaxy.ext.duckdb.DuckDBMetadataStoreConfig.table_prefix
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    table_prefix = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    table_prefix = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__TABLE_PREFIX=...
    ```


::: metaxy.ext.duckdb.DuckDBMetadataStoreConfig.auto_create_tables
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    auto_create_tables = false
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    auto_create_tables = false
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__AUTO_CREATE_TABLES=...
    ```


::: metaxy.ext.duckdb.DuckDBMetadataStoreConfig.database
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    database = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    database = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__DATABASE=...
    ```


::: metaxy.ext.duckdb.DuckDBMetadataStoreConfig.config
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    config = {}
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    config = {}
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__CONFIG=...
    ```


::: metaxy.ext.duckdb.DuckDBMetadataStoreConfig.extensions
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false


::: metaxy.ext.duckdb.DuckDBMetadataStoreConfig.ducklake
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false
