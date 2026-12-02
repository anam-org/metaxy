::: metaxy.ext.clickhouse.engine.ClickHouseEngine
    options:
        heading_level: 3
        members: false
        show_docstring_parameters: false

<a id="metaxy.ext.clickhouse.engine.ClickHouseEngine.connection_string"></a>

#### `connection_string`

ClickHouse connection string, for example `clickhouse://localhost:8443/default`.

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

<a id="metaxy.ext.clickhouse.engine.ClickHouseEngine.connection_params"></a>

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
