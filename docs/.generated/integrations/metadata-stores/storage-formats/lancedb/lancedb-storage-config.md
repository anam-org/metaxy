::: metaxy.ext.lancedb.LanceDBStorageConfig
    options:
        heading_level: 3
        show_root_heading: false
        show_source: false
        show_bases: false
        show_signature: false
        members: false


::: metaxy.ext.lancedb.LanceDBStorageConfig.location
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


::: metaxy.ext.lancedb.LanceDBStorageConfig.connect_kwargs
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage]
    connect_kwargs = {}
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage]
    connect_kwargs = {}
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__CONNECT_KWARGS={}
    ```
