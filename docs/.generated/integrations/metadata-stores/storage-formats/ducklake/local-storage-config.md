::: metaxy.ext.ducklake.LocalStorageConfig
    options:
        heading_level: 4
        show_root_heading: false
        show_source: false
        show_bases: false
        show_signature: false
        members: false


::: metaxy.ext.ducklake.LocalStorageConfig.path
    options:
        heading_level: 5
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage.ducklake.storage]
    path = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage.ducklake.storage]
    path = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__DUCKLAKE__STORAGE__PATH=...
    ```
