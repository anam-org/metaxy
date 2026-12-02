::: metaxy.ext.duckdb.engine.DuckDBEngine
    options:
        heading_level: 3
        members: false
        show_docstring_parameters: false

<a id="metaxy.ext.duckdb.engine.DuckDBEngine.database"></a>

#### `database`

Database path: `:memory:`, a file path, or a remote database such as `md:my_database`.

**Type:** `str | Path` | **Required**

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

---

<a id="metaxy.ext.duckdb.engine.DuckDBEngine.config"></a>

#### `config`

[DuckDB configuration settings](https://duckdb.org/docs/stable/configuration/overview),
for example `{"threads": "4"}`.

**Type:** `dict[str, str] | None`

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

---

<a id="metaxy.ext.duckdb.engine.DuckDBEngine.extensions"></a>

#### `extensions`

DuckDB extensions to install and load on open. A string names an extension
from the `core` repository.

**Type:** `Sequence[str | ExtensionSpec] | None`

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

---
