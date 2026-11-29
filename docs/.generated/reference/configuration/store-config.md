::: metaxy.StoreConfig
    options:
        heading_level: 3
        show_root_heading: false
        show_source: false
        show_bases: false
        show_signature: false
        members: false


::: metaxy.StoreConfig.type
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev]
    type = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev]
    type = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__TYPE=...
    ```


::: metaxy.StoreConfig.config
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev]
    config = {}
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev]
    config = {}
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__CONFIG={}
    ```
