"""SQLAlchemy integration plugin for metaxy.

This module provides SQLAlchemy Table definitions and helpers for metaxy system tables
and user-defined feature tables. These can be used with migration tools like Alembic.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from sqlalchemy import Column, DateTime, Index, MetaData, String, Table

from metaxy._decorators import experimental, public
from metaxy.config import MetaxyConfig
from metaxy.metadata_store.system import EVENTS_KEY, FEATURE_VERSIONS_KEY
from metaxy.metadata_store.table_ref import SQLTableIdentifier
from metaxy.models.constants import (
    METAXY_DEFINITION_VERSION,
    METAXY_FEATURE_VERSION,
    METAXY_PROJECT_VERSION,
)
from metaxy.models.feature_spec import FeatureSpec

if TYPE_CHECKING:
    from metaxy.metadata_store import MetadataStore
    from metaxy.models.types import FeatureKey


# System Tables


def create_system_tables(
    metadata: MetaData,
    table_identifier: Callable[[FeatureKey], SQLTableIdentifier] = lambda key: SQLTableIdentifier(key.table_name),
) -> tuple[Table, Table]:
    """Create system table definitions in the given metadata.

    System tables always include primary key constraints since they are controlled by metaxy.

    Args:
        metadata: SQLAlchemy MetaData object to add tables to
        table_identifier: Returns the identifier of the SQL table of a system table key

    Returns:
        Tuple of (feature_versions_table, events_table)
    """
    feature_versions_id = table_identifier(FEATURE_VERSIONS_KEY)
    events_id = table_identifier(EVENTS_KEY)
    feature_versions_name = feature_versions_id.table_name
    events_name = events_id.table_name

    feature_versions_table = Table(
        feature_versions_name,
        metadata,
        # Composite primary key
        Column("project", String, primary_key=True, index=True),
        Column("feature_key", String, primary_key=True, index=True),
        Column(METAXY_DEFINITION_VERSION, String, primary_key=True),
        # Versioning columns
        Column(METAXY_FEATURE_VERSION, String, index=True),
        Column(METAXY_PROJECT_VERSION, String, index=True),
        # Metadata columns
        Column("recorded_at", DateTime, index=True),
        Column("feature_spec", String),
        Column("feature_schema", String),
        Column("feature_class_path", String),
        Column("tags", String, default="{}"),
        Column("deleted_at", DateTime, nullable=True),
        Index(
            f"idx_{feature_versions_name}_lookup",
            "project",
            "feature_key",
            METAXY_FEATURE_VERSION,
        ),
        schema=feature_versions_id.database,
        extend_existing=True,
    )

    events_table = Table(
        events_name,
        metadata,
        # Composite primary key matching Polars append-only storage
        Column("project", String, primary_key=True, index=True),
        Column("execution_id", String, primary_key=True, index=True),
        Column("timestamp", DateTime, primary_key=True),
        # Event fields
        Column("event_type", String, index=True),
        Column("feature_key", String, nullable=True, index=True),
        Column("payload", String, default=""),
        Index(
            f"idx_{events_name}_lookup",
            "project",
            "execution_id",
            "event_type",
        ),
        schema=events_id.database,
        extend_existing=True,
    )

    return feature_versions_table, events_table


def _get_store_sqlalchemy_url(
    store: MetadataStore,
    protocol: str | None = None,
    port: int | None = None,
) -> str:
    """Get SQLAlchemy URL from an MetadataStore instance.

    Args:
        store: MetadataStore instance
        protocol: Optional protocol (drivername) to replace the existing one.
            Useful when Ibis uses a different protocol than SQLAlchemy requires.
        port: Optional port to replace the existing one. Useful when the
            SQLAlchemy driver uses a different port than Ibis.

    Returns:
        SQLAlchemy connection URL string

    Raises:
        ValueError: If sqlalchemy_url is empty
    """
    if not store.sqlalchemy_url:
        raise ValueError("MetadataStore has an empty `sqlalchemy_url`.")

    base_url = store.sqlalchemy_url

    if protocol is None and port is None:
        return base_url

    from sqlalchemy.engine.url import make_url

    url = make_url(base_url)
    url = url.set(drivername=protocol, port=port)

    return url.render_as_string(hide_password=False)


def _get_system_metadata(store: MetadataStore) -> MetaData:
    """Create SQLAlchemy metadata containing the system tables of `store`.

    System tables always include primary key constraints.
    """
    metadata = MetaData()
    create_system_tables(metadata, table_identifier=store.get_table_identifier)
    return metadata


@public
@experimental
def get_system_slqa_metadata(
    store: MetadataStore,
    protocol: str | None = None,
    port: int | None = None,
) -> tuple[str, MetaData]:
    """Get SQLAlchemy URL and Metaxy system tables metadata for a metadata store.

    This function retrieves both the connection URL and system table metadata
    for a store, with the store's `table_prefix` automatically applied to table names.

    Args:
        store: MetadataStore instance
        protocol: Optional protocol (drivername) to replace the existing one in the URL.
            Useful when Ibis uses a different protocol than SQLAlchemy requires.
        port: Optional port to replace the existing one in the URL.
            Useful when the SQLAlchemy driver uses a different port than Ibis.

    Returns:
        Tuple of (sqlalchemy_url, system_metadata)

    Raises:
        ValueError: If store's sqlalchemy_url is empty

    Note:
        Metadata stores do their best at providing the correct `sqlalchemy_url`, so you typically don't need to modify the output of this function.
    """
    url = _get_store_sqlalchemy_url(store, protocol=protocol, port=port)
    metadata = _get_system_metadata(store)
    return url, metadata


def _get_features_metadata(
    source_metadata: MetaData,
    store: MetadataStore,
    project: str | None = None,
    filter_by_project: bool = True,
    inject_primary_key: bool | None = None,
    inject_index: bool | None = None,
) -> MetaData:
    """Filter user-defined feature tables from source metadata by project.

    This function must be called after init() to ensure features are loaded.

    Args:
        source_metadata: Source SQLAlchemy MetaData to filter (e.g., SQLModel.metadata)
        store: MetadataStore instance (used to get table_prefix)
        project: Project name to filter by. If None, uses MetaxyConfig.get().project
        filter_by_project: If True, only include features for the specified project.
        inject_primary_key: If True, inject composite primary key constraints.
                           Defaults to False.
        inject_index: If True, inject composite index.
                     Defaults to False.

    Returns:
        Filtered SQLAlchemy MetaData containing only project-scoped feature tables
    """
    from metaxy.models.feature import FeatureGraph

    config = MetaxyConfig.get(load=True)

    if project is None:
        project = config.project

    if inject_primary_key is None:
        inject_primary_key = False
    if inject_index is None:
        inject_index = False

    # Get the active feature graph
    graph = FeatureGraph.get_active()

    # Compute expected table names for features in the project
    expected_table_names = set()
    feature_specs_by_table_name = {}

    for feature_key, definition in graph.feature_definitions_by_key.items():
        # Filter by project if requested
        if filter_by_project:
            if definition.project != project:
                continue

        table_name = store.get_table_identifier(feature_key).qualified_name

        expected_table_names.add(table_name)
        feature_specs_by_table_name[table_name] = definition.spec

    # Filter source metadata to only include expected tables
    filtered_metadata = MetaData()

    for table_name, table in source_metadata.tables.items():
        if table_name in expected_table_names:
            # Copy table to filtered metadata
            new_table = table.to_metadata(filtered_metadata)

            # Inject constraints if requested
            spec = feature_specs_by_table_name[table_name]
            _inject_constraints(
                table=new_table,
                spec=spec,
                inject_primary_key=inject_primary_key,
                inject_index=inject_index,
            )

    return filtered_metadata


def _inject_constraints(
    table: Table,
    spec: FeatureSpec,
    inject_primary_key: bool,
    inject_index: bool,
) -> None:
    """Inject primary key and/or index constraints on a table.

    Args:
        table: SQLAlchemy Table to modify
        spec: Feature specification with id_columns
        inject_primary_key: If True, inject composite primary key
        inject_index: If True, inject composite index
    """
    from sqlalchemy import PrimaryKeyConstraint

    from metaxy.models.constants import METAXY_FEATURE_VERSION, get_lifecycle_system_columns

    # Composite key/index columns: feature version + IDs + configured update timestamp
    _, updated_at_column, _ = get_lifecycle_system_columns()
    key_columns = [METAXY_FEATURE_VERSION, *spec.id_columns, updated_at_column]

    if inject_primary_key:
        table.append_constraint(PrimaryKeyConstraint(*key_columns, name="metaxy_pk"))

    if inject_index:
        table.append_constraint(Index("metaxy_idx", *key_columns))


@experimental
@public
def filter_feature_sqla_metadata(
    store: MetadataStore,
    source_metadata: MetaData,
    project: str | None = None,
    filter_by_project: bool = True,
    inject_primary_key: bool | None = None,
    inject_index: bool | None = None,
    protocol: str | None = None,
    port: int | None = None,
) -> tuple[str, MetaData]:
    """Get SQLAlchemy URL and feature table metadata for a metadata store.

    This function filters the source metadata to include only feature tables
    belonging to the specified project, and returns the connection URL for the store.

    This function must be called after init() to ensure features are loaded.

    Args:
        store: MetadataStore instance
        source_metadata: Source SQLAlchemy MetaData to filter.
        project: Project name to filter by. If None, uses MetaxyConfig.get().project
        filter_by_project: If True, only include features for the specified project.
                          If False, include all features.
        inject_primary_key: If True, inject composite primary key constraints.
                           Defaults to False.
        inject_index: If True, inject composite index.
                     Defaults to False.
        protocol: Optional protocol to replace the existing one in the URL.
            Useful when Ibis uses a different protocol than SQLAlchemy requires.
        port: Optional port to replace the existing one in the URL.
            Useful when the SQLAlchemy driver uses a different port than Ibis.

    Returns:
        Tuple of (sqlalchemy_url, filtered_metadata)

    Raises:
        ValueError: If store's sqlalchemy_url is empty
        ImportError: If source_metadata is None and SQLModel is not installed

    Note:
        Metadata stores do their best at providing the correct `sqlalchemy_url`, so you typically don't need to modify the output of this function.

    Example: Basic Usage

        <!-- skip next -->
        ```py
        from metaxy.ext.sqlalchemy import filter_feature_sqla_metadata
        from sqlalchemy import MetaData

        # Load features first
        mx.init()

        # Get store instance
        config = mx.MetaxyConfig.get()
        store = config.get_store("my_store")

        my_metadata = MetaData()
        # ... define tables in my_metadata ...

        # apply the filter function
        url, metadata = filter_feature_sqla_metadata(store, source_metadata=my_metadata)
        ```

    Example: With SQLModel

        <!-- skip next -->
        ```py
        from sqlmodel import SQLModel

        url, metadata = filter_feature_sqla_metadata(store, SQLModel.metadata)
        ```
    """
    url = _get_store_sqlalchemy_url(store, protocol=protocol, port=port)
    metadata = _get_features_metadata(
        source_metadata=source_metadata,
        store=store,
        project=project,
        filter_by_project=filter_by_project,
        inject_primary_key=inject_primary_key,
        inject_index=inject_index,
    )
    return url, metadata
