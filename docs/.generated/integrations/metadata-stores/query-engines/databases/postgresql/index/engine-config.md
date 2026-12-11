::: metaxy.ext.postgresql.engine.PostgreSQLEngine
    options:
        heading_level: 3
        members: false
        show_docstring_parameters: false

::: metaxy.ext.postgresql.engine.PostgreSQLEngine.connection_string
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false

=== "metaxy.toml"

    ```toml
    [stores.dev.engine]
    connection_string = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.engine]
    connection_string = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__ENGINE__CONNECTION_STRING=...
    ```

::: metaxy.ext.postgresql.engine.PostgreSQLEngine.connection_params
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false

=== "metaxy.toml"

    ```toml
    [stores.dev.engine]
    connection_params = {}
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.engine]
    connection_params = {}
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__ENGINE__CONNECTION_PARAMS=...
    ```

::: metaxy.ext.postgresql.engine.PostgreSQLEngine.keep_connection_open
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false

=== "metaxy.toml"

    ```toml
    [stores.dev.engine]
    keep_connection_open = false
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.engine]
    keep_connection_open = false
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__ENGINE__KEEP_CONNECTION_OPEN=false
    ```
