::: metaxy.ext.ibis.IbisStorage
    options:
        heading_level: 3
        show_root_heading: true
        show_source: false
        show_bases: false
        show_signature: false
        members: false


::: metaxy.ext.ibis.IbisStorage.database
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage]
    database = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage]
    database = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__DATABASE=...
    ```
