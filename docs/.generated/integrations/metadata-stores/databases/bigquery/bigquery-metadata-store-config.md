::: metaxy.ext.bigquery.BigQueryMetadataStoreConfig
    options:
        heading_level: 3
        show_root_heading: false
        show_source: false
        show_bases: false
        show_signature: false
        members: false


::: metaxy.ext.bigquery.BigQueryMetadataStoreConfig.fallback_stores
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


::: metaxy.ext.bigquery.BigQueryMetadataStoreConfig.hash_algorithm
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


::: metaxy.ext.bigquery.BigQueryMetadataStoreConfig.versioning_engine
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


::: metaxy.ext.bigquery.BigQueryMetadataStoreConfig.connection_string
    options:
        heading_level: 4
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


::: metaxy.ext.bigquery.BigQueryMetadataStoreConfig.connection_params
    options:
        heading_level: 4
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


::: metaxy.ext.bigquery.BigQueryMetadataStoreConfig.table_prefix
    options:
        heading_level: 4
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


::: metaxy.ext.bigquery.BigQueryMetadataStoreConfig.auto_create_tables
    options:
        heading_level: 4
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


::: metaxy.ext.bigquery.BigQueryMetadataStoreConfig.project_id
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    project_id = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    project_id = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__PROJECT_ID=...
    ```


::: metaxy.ext.bigquery.BigQueryMetadataStoreConfig.dataset_id
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    dataset_id = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    dataset_id = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__DATASET_ID=...
    ```


::: metaxy.ext.bigquery.BigQueryMetadataStoreConfig.credentials_path
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    credentials_path = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    credentials_path = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__CREDENTIALS_PATH=...
    ```


::: metaxy.ext.bigquery.BigQueryMetadataStoreConfig.credentials
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    credentials = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    credentials = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__CREDENTIALS=...
    ```


::: metaxy.ext.bigquery.BigQueryMetadataStoreConfig.location
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    location = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    location = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__LOCATION=...
    ```
