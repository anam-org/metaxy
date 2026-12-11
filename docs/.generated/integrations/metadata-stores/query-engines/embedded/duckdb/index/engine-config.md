::: metaxy.ext.duckdb.engine.DuckDBEngine
    options:
        heading_level: 3
        members: false
        show_docstring_parameters: false

::: metaxy.ext.duckdb.engine.DuckDBEngine.database
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false

=== "metaxy.toml"

    ```toml
    [stores.dev.engine]
    database = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.engine]
    database = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__ENGINE__DATABASE=...
    ```

::: metaxy.ext.duckdb.engine.DuckDBEngine.config
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false

=== "metaxy.toml"

    ```toml
    [stores.dev.engine]
    config = {}
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.engine]
    config = {}
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__ENGINE__CONFIG=...
    ```

::: metaxy.ext.duckdb.engine.DuckDBEngine.extensions
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false

=== "metaxy.toml"

    ```toml
    [stores.dev.engine]
    extensions = []
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.engine]
    extensions = []
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__ENGINE__EXTENSIONS=...
    ```

::: metaxy.ext.duckdb.engine.DuckDBEngine.keep_connection_open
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
    export METAXY_STORES__DEV__ENGINE__KEEP_CONNECTION_OPEN=...
    ```
