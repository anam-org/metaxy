::: metaxy.ext.postgresql.engine.PostgreSQLEngine
    options:
        heading_level: 3
        members: false
        show_docstring_parameters: false

<a id="metaxy.ext.postgresql.engine.PostgreSQLEngine.connection_string"></a>

#### `connection_string`

PostgreSQL connection string.

**Type:** `str | None`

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

---

<a id="metaxy.ext.postgresql.engine.PostgreSQLEngine.connection_params"></a>

#### `connection_params`

Ibis connection parameters, used if `connection_string` is not set.

**Type:** `dict[str, Any] | None`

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

---
