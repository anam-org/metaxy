::: metaxy.ext.polars.handlers.delta.DeltaMetadataStoreConfig
    options:
        heading_level: 3
        show_root_heading: false
        show_source: false
        show_bases: false
        show_signature: false
        members: false


::: metaxy.ext.polars.handlers.delta.DeltaMetadataStoreConfig.fallback_stores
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


::: metaxy.ext.polars.handlers.delta.DeltaMetadataStoreConfig.hash_algorithm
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


::: metaxy.ext.polars.handlers.delta.DeltaMetadataStoreConfig.versioning_engine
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


::: metaxy.ext.polars.handlers.delta.DeltaMetadataStoreConfig.root_path
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    root_path = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    root_path = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__ROOT_PATH=...
    ```


::: metaxy.ext.polars.handlers.delta.DeltaMetadataStoreConfig.storage_options
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    storage_options = {}
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    storage_options = {}
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__STORAGE_OPTIONS=...
    ```


::: metaxy.ext.polars.handlers.delta.DeltaMetadataStoreConfig.layout
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    layout = "nested"
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    layout = "nested"
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__LAYOUT=nested
    ```


::: metaxy.ext.polars.handlers.delta.DeltaMetadataStoreConfig.delta_write_options
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.config]
    delta_write_options = {}
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.config]
    delta_write_options = {}
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG__DELTA_WRITE_OPTIONS=...
    ```
