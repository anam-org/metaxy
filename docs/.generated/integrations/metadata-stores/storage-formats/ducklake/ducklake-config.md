::: metaxy.ext.ducklake.DuckLakeConfig
    options:
        heading_level: 3
        show_root_heading: false
        show_source: false
        show_bases: false
        show_signature: false
        members: false


::: metaxy.ext.ducklake.DuckLakeConfig.catalog
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


::: metaxy.ext.ducklake.DuckLakeConfig.storage
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


::: metaxy.ext.ducklake.DuckLakeConfig.alias
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage.ducklake]
    alias = "ducklake"
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage.ducklake]
    alias = "ducklake"
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__DUCKLAKE__ALIAS=ducklake
    ```


::: metaxy.ext.ducklake.DuckLakeConfig.attach_options
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage.ducklake]
    attach_options = {}
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage.ducklake]
    attach_options = {}
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__DUCKLAKE__ATTACH_OPTIONS={}
    ```


::: metaxy.ext.ducklake.DuckLakeConfig.data_inlining_row_limit
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage.ducklake]
    data_inlining_row_limit = 0
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage.ducklake]
    data_inlining_row_limit = 0
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__DUCKLAKE__DATA_INLINING_ROW_LIMIT=...
    ```
