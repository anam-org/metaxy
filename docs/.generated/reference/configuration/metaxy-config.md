::: metaxy.config.MetaxyConfig
    options:
        heading_level: 3
        show_root_heading: false
        show_source: false
        show_bases: false
        show_signature: false
        members: false


::: metaxy.config.MetaxyConfig.store
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    store = "dev"
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy]
    store = "dev"
    ```

=== "Environment Variable"

    ```bash
    export METAXY_STORE=dev
    ```


::: metaxy.config.MetaxyConfig.stores
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


::: metaxy.config.MetaxyConfig.extend
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    extend = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy]
    extend = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_EXTEND=...
    ```


::: metaxy.config.MetaxyConfig.entrypoints
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    entrypoints = []
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy]
    entrypoints = []
    ```

=== "Environment Variable"

    ```bash
    export METAXY_ENTRYPOINTS=[]
    ```


::: metaxy.config.MetaxyConfig.hash_truncation_length
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    hash_truncation_length = 8
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy]
    hash_truncation_length = 8
    ```

=== "Environment Variable"

    ```bash
    export METAXY_HASH_TRUNCATION_LENGTH=8
    ```


::: metaxy.config.MetaxyConfig.auto_create_tables
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    auto_create_tables = false
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy]
    auto_create_tables = false
    ```

=== "Environment Variable"

    ```bash
    export METAXY_AUTO_CREATE_TABLES=false
    ```


::: metaxy.config.MetaxyConfig.created_at_column
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    created_at_column = "metaxy_created_at"
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy]
    created_at_column = "metaxy_created_at"
    ```

=== "Environment Variable"

    ```bash
    export METAXY_CREATED_AT_COLUMN=metaxy_created_at
    ```


::: metaxy.config.MetaxyConfig.updated_at_column
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    updated_at_column = "metaxy_updated_at"
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy]
    updated_at_column = "metaxy_updated_at"
    ```

=== "Environment Variable"

    ```bash
    export METAXY_UPDATED_AT_COLUMN=metaxy_updated_at
    ```


::: metaxy.config.MetaxyConfig.deleted_at_column
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    deleted_at_column = "metaxy_deleted_at"
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy]
    deleted_at_column = "metaxy_deleted_at"
    ```

=== "Environment Variable"

    ```bash
    export METAXY_DELETED_AT_COLUMN=metaxy_deleted_at
    ```


::: metaxy.config.MetaxyConfig.project
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    project = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy]
    project = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_PROJECT=...
    ```


::: metaxy.config.MetaxyConfig.locked
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    locked = false
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy]
    locked = false
    ```

=== "Environment Variable"

    ```bash
    export METAXY_LOCKED=...
    ```


::: metaxy.config.MetaxyConfig.sync
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    sync = true
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy]
    sync = true
    ```

=== "Environment Variable"

    ```bash
    export METAXY_SYNC=true
    ```


::: metaxy.config.MetaxyConfig.extra_features
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


::: metaxy.config.MetaxyConfig.metaxy_lock_path
    options:
        heading_level: 4
        show_root_heading: true
        show_root_full_path: false
        show_source: false


=== "metaxy.toml"

    ```toml
    metaxy_lock_path = "..."
    ```

=== "pyproject.toml"

    ```toml
    [tool.metaxy]
    metaxy_lock_path = "..."
    ```

=== "Environment Variable"

    ```bash
    export METAXY_METAXY_LOCK_PATH=...
    ```
