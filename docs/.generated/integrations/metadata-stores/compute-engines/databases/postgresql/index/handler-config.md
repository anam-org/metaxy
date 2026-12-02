::: metaxy.ext.postgresql.handlers.native.PostgreSQLTableHandler
    options:
        heading_level: 3
        members: false
        show_docstring_parameters: false

::: metaxy.ext.postgresql.handlers.native.PostgreSQLTableHandler.auto_cast_struct_for_jsonb
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false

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
