::: metaxy.ext.ducklake.MotherDuckCatalogConfig
    options:
        heading_level: 4
        show_root_heading: false
        show_source: false
        show_bases: false
        show_signature: false
        members: false


::: metaxy.ext.ducklake.MotherDuckCatalogConfig.database
    options:
        heading_level: 5
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage.ducklake.catalog]
    database = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage.ducklake.catalog]
    database = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__DUCKLAKE__CATALOG__DATABASE=...
    ```


::: metaxy.ext.ducklake.MotherDuckCatalogConfig.region
    options:
        heading_level: 5
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage.ducklake.catalog]
    region = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage.ducklake.catalog]
    region = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__DUCKLAKE__CATALOG__REGION=...
    ```
