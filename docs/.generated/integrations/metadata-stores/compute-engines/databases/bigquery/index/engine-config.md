::: metaxy.ext.bigquery.engine.BigQueryEngine
    options:
        heading_level: 3
        members: false
        show_docstring_parameters: false

<a id="metaxy.ext.bigquery.engine.BigQueryEngine.project_id"></a>

#### `project_id`

Google Cloud project ID that contains the dataset.

**Type:** `str | None`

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

---

<a id="metaxy.ext.bigquery.engine.BigQueryEngine.dataset_id"></a>

#### `dataset_id`

BigQuery dataset that stores the metadata tables.

**Type:** `str | None`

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

---

<a id="metaxy.ext.bigquery.engine.BigQueryEngine.credentials_path"></a>

#### `credentials_path`

Path to a service account JSON file.

**Type:** `str | None`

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

---

<a id="metaxy.ext.bigquery.engine.BigQueryEngine.location"></a>

#### `location`

Default location of BigQuery resources, for example `US` or `EU`.

**Type:** `str | None`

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

---

<a id="metaxy.ext.bigquery.engine.BigQueryEngine.connection_params"></a>

#### `connection_params`

Ibis connection parameters. If set, the other connection arguments are ignored.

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
