::: metaxy.ext.ducklake.PostgresCatalogConfig
    options:
        heading_level: 4
        show_root_heading: true
        show_source: false
        show_bases: false
        show_signature: false
        members: false


::: metaxy.ext.ducklake.PostgresCatalogConfig.database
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


::: metaxy.ext.ducklake.PostgresCatalogConfig.user
    options:
        heading_level: 5
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage.ducklake.catalog]
    user = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage.ducklake.catalog]
    user = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__DUCKLAKE__CATALOG__USER=...
    ```


::: metaxy.ext.ducklake.PostgresCatalogConfig.password
    options:
        heading_level: 5
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage.ducklake.catalog]
    password = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage.ducklake.catalog]
    password = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__DUCKLAKE__CATALOG__PASSWORD=...
    ```


::: metaxy.ext.ducklake.PostgresCatalogConfig.host
    options:
        heading_level: 5
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage.ducklake.catalog]
    host = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage.ducklake.catalog]
    host = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__DUCKLAKE__CATALOG__HOST=...
    ```


::: metaxy.ext.ducklake.PostgresCatalogConfig.port
    options:
        heading_level: 5
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage.ducklake.catalog]
    port = 5432
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage.ducklake.catalog]
    port = 5432
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__DUCKLAKE__CATALOG__PORT=5432
    ```


::: metaxy.ext.ducklake.PostgresCatalogConfig.secret_name
    options:
        heading_level: 5
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage.ducklake.catalog]
    secret_name = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage.ducklake.catalog]
    secret_name = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__DUCKLAKE__CATALOG__SECRET_NAME=...
    ```


::: metaxy.ext.ducklake.PostgresCatalogConfig.secret_parameters
    options:
        heading_level: 5
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage.ducklake.catalog]
    secret_parameters = {}
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage.ducklake.catalog]
    secret_parameters = {}
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__DUCKLAKE__CATALOG__SECRET_PARAMETERS=...
    ```


::: metaxy.ext.ducklake.PostgresCatalogConfig.pool_idle_timeout_millis
    options:
        heading_level: 5
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    [stores.dev.storage.ducklake.catalog]
    pool_idle_timeout_millis = 1000
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.storage.ducklake.catalog]
    pool_idle_timeout_millis = 1000
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__STORAGE__DUCKLAKE__CATALOG__POOL_IDLE_TIMEOUT_MILLIS=1000
    ```
