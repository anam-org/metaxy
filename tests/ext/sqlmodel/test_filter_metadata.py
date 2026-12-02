"""Tests for filter_feature_sqlmodel_metadata."""

import pytest
from metaxy import FeatureKey, FeatureSpec, FieldKey, FieldSpec
from metaxy.config import MetaxyConfig, StoreConfig
from metaxy.ext.sqlmodel import (
    BaseSQLModelFeature,
    filter_feature_sqlmodel_metadata,
)
from sqlmodel import Field, SQLModel


@pytest.fixture(scope="function", autouse=True)
def _clear_sqlmodel_metadata():
    """Clear SQLModel metadata before each test."""
    SQLModel.metadata.clear()
    yield
    SQLModel.metadata.clear()


def test_filter_feature_sqlmodel_metadata_keeps_feature_table_names():
    """Test that filter_feature_sqlmodel_metadata keeps the table names derived from feature keys."""

    config = MetaxyConfig(
        project="test_project",
        stores={"store": StoreConfig(engine={"type": "metaxy.ext.duckdb.engine.DuckDBEngine", "database": ":memory:"})},
        store="store",
    )

    with config.use():

        class TestFeature2(
            BaseSQLModelFeature,
            table=True,
            spec=FeatureSpec(
                key=FeatureKey(["test", "feature2"]),
                id_columns=["id"],
                fields=[FieldSpec(key=FieldKey(["value"]), code_version="1")],
            ),
        ):
            __metaxy_project__ = "test_project"
            id: str = Field(primary_key=True)
            value: str

        store = config.get_store()

        # Filter SQLModel metadata
        url, metadata = filter_feature_sqlmodel_metadata(store, SQLModel.metadata)

        assert "test__feature2" in metadata.tables


def test_custom_tablename_raises_error():
    """Test that defining custom __tablename__ raises an error.

    Custom __tablename__ is forbidden because it would be inconsistent with
    the metadata store's get_table_name() method.
    """

    # Create config
    config = MetaxyConfig(
        project="test_project",
        stores={
            "default_store": StoreConfig(
                engine={"type": "metaxy.ext.duckdb.engine.DuckDBEngine", "database": ":memory:"}
            )
        },
        store="default_store",
    )

    with config.use():
        # Attempting to define custom __tablename__ should raise ValueError
        with pytest.raises(ValueError, match="Cannot define custom __tablename__"):

            class CustomTableFeature(
                BaseSQLModelFeature,
                table=True,
                spec=FeatureSpec(
                    key=FeatureKey(["my", "feature"]),
                    id_columns=["id"],
                    fields=[FieldSpec(key=FieldKey(["value"]), code_version="1")],
                ),
            ):
                __tablename__: str = "my_custom_table"
                project = "test_project"
                id: str = Field(primary_key=True)
                value: str


class TestProtocolParameter:
    """Tests for the protocol parameter in filter_feature_sqlmodel_metadata."""

    def test_protocol_override_replaces_url_protocol(self):
        """Test that protocol parameter replaces the URL protocol."""
        config = MetaxyConfig(
            project="test_project",
            stores={
                "test_store": StoreConfig(
                    engine={"type": "metaxy.ext.duckdb.engine.DuckDBEngine", "database": "test.db"}
                )
            },
            store="test_store",
        )

        with config.use():

            class ProtocolTestFeature(
                BaseSQLModelFeature,
                table=True,
                spec=FeatureSpec(
                    key=FeatureKey(["protocol", "test"]),
                    id_columns=["id"],
                    fields=[FieldSpec(key=FieldKey(["value"]), code_version="1")],
                ),
            ):
                __metaxy_project__ = "test_project"
                id: str = Field(primary_key=True)
                value: str

            store = config.get_store()

            # Without protocol override
            url_default, _ = filter_feature_sqlmodel_metadata(store, SQLModel.metadata)
            assert url_default == "duckdb:///test.db"

            # With protocol override
            url_override, metadata = filter_feature_sqlmodel_metadata(
                store, SQLModel.metadata, protocol="clickhouse+native"
            )
            assert url_override == "clickhouse+native:///test.db"
            # Metadata should still be filtered correctly
            assert "protocol__test" in metadata.tables

    def test_protocol_none_preserves_original_url(self):
        """Test that protocol=None preserves the original URL."""
        config = MetaxyConfig(
            project="test_project",
            stores={
                "test_store": StoreConfig(
                    engine={"type": "metaxy.ext.duckdb.engine.DuckDBEngine", "database": "mydb.db"}
                )
            },
            store="test_store",
        )

        with config.use():

            class ProtocolNoneFeature(
                BaseSQLModelFeature,
                table=True,
                spec=FeatureSpec(
                    key=FeatureKey(["protocol", "none"]),
                    id_columns=["id"],
                    fields=[FieldSpec(key=FieldKey(["value"]), code_version="1")],
                ),
            ):
                id: str = Field(primary_key=True)
                value: str

            store = config.get_store()
            url, _ = filter_feature_sqlmodel_metadata(store, SQLModel.metadata, protocol=None)
            assert url == "duckdb:///mydb.db"
