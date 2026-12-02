::: metaxy.ext.postgresql.handlers.native.PostgreSQLTableHandler
    options:
        heading_level: 3
        members: false
        show_docstring_parameters: false

<a id="metaxy.ext.postgresql.handlers.native.PostgreSQLTableHandler.auto_cast_struct_for_jsonb"></a>

#### `auto_cast_struct_for_jsonb`

Whether to store all Struct columns as `JSONB`.
Metaxy system columns are always stored as `JSONB`.

**Type:** `bool` | **Default:** `True`

=== "metaxy.toml"

    ```toml
    [[stores.dev.handlers]]
    type = "metaxy.ext.postgresql.handlers.native.PostgreSQLTableHandler"
    auto_cast_struct_for_jsonb = true
    ```

=== "pyproject.toml"

    ```toml
    [[tool.metaxy.stores.dev.handlers]]
    type = "metaxy.ext.postgresql.handlers.native.PostgreSQLTableHandler"
    auto_cast_struct_for_jsonb = true
    ```

---
