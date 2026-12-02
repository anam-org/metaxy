::: metaxy.ext.polars.handlers.delta.DeltaStorageConfig
    options:
        heading_level: 3
        show_root_heading: false
        show_source: false
        show_bases: false
        show_signature: false
        members: false


::: metaxy.ext.polars.handlers.delta.DeltaStorageConfig.location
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


::: metaxy.ext.polars.handlers.delta.DeltaStorageConfig.layout
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage]
    layout = "nested"
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage]
    layout = "nested"
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__LAYOUT=nested
    ```


::: metaxy.ext.polars.handlers.delta.DeltaStorageConfig.storage_options
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage]
    storage_options = {}
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage]
    storage_options = {}
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__STORAGE_OPTIONS={}
    ```


::: metaxy.ext.polars.handlers.delta.DeltaStorageConfig.write_options
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage]
    write_options = {}
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage]
    write_options = {}
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__WRITE_OPTIONS={}
    ```
