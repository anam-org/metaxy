<a id="metaxy.ext.postgresql.PostgreSQLTableHandler.auto_cast_struct_for_jsonb"></a>

#### `auto_cast_struct_for_jsonb`

Whether to store all Struct columns as `JSONB`.
Metaxy system columns are always stored as `JSONB`.

**Type:** `bool` | **Default:** `True`

=== "metaxy.toml"

    ```toml
    [[stores.dev.handlers]]
    type = "metaxy.ext.postgresql.PostgreSQLTableHandler"
    auto_cast_struct_for_jsonb = true
    ```

=== "pyproject.toml"

    ```toml
    [[tool.metaxy.stores.dev.handlers]]
    type = "metaxy.ext.postgresql.PostgreSQLTableHandler"
    auto_cast_struct_for_jsonb = true
    ```

---
