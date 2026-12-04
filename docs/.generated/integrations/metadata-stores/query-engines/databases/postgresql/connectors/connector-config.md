::: metaxy.ext.postgresql.connectors.native.PostgreSQLTableConnector
    options:
        heading_level: 2
        members: false
        show_docstring_parameters: false

::: metaxy.ext.postgresql.connectors.native.PostgreSQLTableConnector.auto_cast_struct_for_jsonb
    options:
        heading_level: 3
        show_root_heading: true
        show_root_full_path: false
        show_source: false

=== "metaxy.toml"

    ```toml
    [[stores.dev.connectors]]
    type = "metaxy.ext.postgresql.connectors.native.PostgreSQLTableConnector"
    auto_cast_struct_for_jsonb = true
    ```

=== "pyproject.toml"

    ```toml
    [[tool.metaxy.stores.dev.connectors]]
    type = "metaxy.ext.postgresql.connectors.native.PostgreSQLTableConnector"
    auto_cast_struct_for_jsonb = true
    ```
