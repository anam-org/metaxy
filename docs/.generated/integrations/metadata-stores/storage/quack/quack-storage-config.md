::: metaxy.ext.duckdb.QuackStorageConfig
    options:
        heading_level: 3
        show_root_heading: false
        show_source: false
        show_bases: false
        show_signature: false
        members: false


::: metaxy.ext.duckdb.QuackStorageConfig.uri
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage]
    uri = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage]
    uri = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__URI=...
    ```


::: metaxy.ext.duckdb.QuackStorageConfig.token
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage]
    token = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage]
    token = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__TOKEN=...
    ```


::: metaxy.ext.duckdb.QuackStorageConfig.alias
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage]
    alias = "quack"
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage]
    alias = "quack"
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__ALIAS=quack
    ```


::: metaxy.ext.duckdb.QuackStorageConfig.disable_ssl
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage]
    disable_ssl = false
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage]
    disable_ssl = false
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__DISABLE_SSL=...
    ```
