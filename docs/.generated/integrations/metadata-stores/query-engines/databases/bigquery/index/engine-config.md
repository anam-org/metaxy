::: metaxy.ext.bigquery.engine.BigQueryEngine
    options:
        heading_level: 3
        members: false
        show_docstring_parameters: false

::: metaxy.ext.bigquery.engine.BigQueryEngine.project_id
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false

=== "metaxy.toml"

    ```toml
    [stores.dev.engine]
    project_id = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.engine]
    project_id = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__ENGINE__PROJECT_ID=...
    ```

::: metaxy.ext.bigquery.engine.BigQueryEngine.dataset_id
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false

=== "metaxy.toml"

    ```toml
    [stores.dev.engine]
    dataset_id = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.engine]
    dataset_id = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__ENGINE__DATASET_ID=...
    ```

::: metaxy.ext.bigquery.engine.BigQueryEngine.credentials_path
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false

=== "metaxy.toml"

    ```toml
    [stores.dev.engine]
    credentials_path = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.engine]
    credentials_path = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__ENGINE__CREDENTIALS_PATH=...
    ```

::: metaxy.ext.bigquery.engine.BigQueryEngine.location
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false

=== "metaxy.toml"

    ```toml
    [stores.dev.engine]
    location = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy.stores.dev.engine]
    location = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORES__DEV__ENGINE__LOCATION=...
    ```

::: metaxy.ext.bigquery.engine.BigQueryEngine.connection_params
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

::: metaxy.ext.bigquery.engine.BigQueryEngine.keep_connection_open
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
