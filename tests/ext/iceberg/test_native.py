"""Apache Iceberg metadata store tests."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
import pytest
from metaxy import BaseFeature, HashAlgorithm
from metaxy.ext.iceberg import IcebergStorageConfig
from metaxy.ext.polars.engine import PolarsEngine
from metaxy.ext.polars.handlers.iceberg import PolarsIcebergHandler
from metaxy.metadata_store import MetadataStore
from metaxy.models.feature_definition import FeatureDefinition
from metaxy.models.types import FeatureKey
from metaxy.utils import collect_to_polars

if TYPE_CHECKING:
    from pyiceberg.catalog import Catalog

from tests.metadata_stores.shared import (
    CRUDTests,
    DeletionTests,
    DisplayTests,
    FilterTests,
    MapDtypeTests,
    ResolveUpdateTests,
    VersioningTests,
    WriteTests,
)


@pytest.fixture
def iceberg_store(tmp_path: Path) -> MetadataStore:
    """Default Iceberg store with warehouse at tmp_path/iceberg_store."""
    return MetadataStore(engine=PolarsEngine(), storage=IcebergStorageConfig(location=str(tmp_path / "iceberg_store")))


@pytest.fixture
def iceberg_custom_ns_store(tmp_path: Path) -> MetadataStore:
    """Iceberg store with a custom namespace."""
    return MetadataStore(
        engine=PolarsEngine(),
        storage=IcebergStorageConfig(location=str(tmp_path / "iceberg_store"), namespace="custom_ns"),
    )


@pytest.mark.iceberg
@pytest.mark.polars
class TestIceberg(
    CRUDTests,
    DeletionTests,
    DisplayTests,
    FilterTests,
    MapDtypeTests,
    ResolveUpdateTests,
    VersioningTests,
    WriteTests,
):
    @pytest.fixture
    def store(self, tmp_path: Path) -> MetadataStore:
        return MetadataStore(
            engine=PolarsEngine(),
            storage=IcebergStorageConfig(location=str(tmp_path / "iceberg_store")),
            hash_algorithm=HashAlgorithm.XXHASH64,
        )


def iceberg_storage(store: MetadataStore) -> IcebergStorageConfig:
    """The Iceberg storage of `store`."""
    assert isinstance(store.storage, IcebergStorageConfig)
    return store.storage


def iceberg_catalog(store: MetadataStore) -> Catalog:
    """The PyIceberg catalog of the open `store`."""
    storage = iceberg_storage(store)
    handler = store.engine.get_handler(storage)
    assert isinstance(handler, PolarsIcebergHandler)
    return handler.catalog(storage)


def test_iceberg_table_identifier(iceberg_store: MetadataStore) -> None:
    """The storage maps feature keys to (namespace, table_name) identifiers."""
    storage = iceberg_storage(iceberg_store)
    assert storage.resolve(FeatureKey("feature")).identifier == ("metaxy", "feature")
    assert storage.resolve(FeatureKey("a/b/c")).identifier == ("metaxy", "a__b__c")
    assert storage.resolve(FeatureKey("my_feature/v1")).identifier == ("metaxy", "my_feature__v1")


def test_iceberg_schema_evolution(iceberg_store: MetadataStore, test_features: dict[str, FeatureDefinition]) -> None:
    """Verify schema evolution when writing with new columns."""
    feature_cls = test_features["UpstreamFeatureA"]

    with iceberg_store.open("w") as store:
        store.write(
            feature_cls,
            pl.DataFrame(
                {
                    "sample_uid": [1],
                    "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h1"}],
                }
            ),
        )

        store.write(
            feature_cls,
            pl.DataFrame(
                {
                    "sample_uid": [2],
                    "metaxy_provenance_by_field": [{"frames": "h2", "audio": "h2"}],
                    "extra_col": ["new"],
                }
            ),
        )

        result = store.read(feature_cls)
        assert result is not None
        collected = result.collect().to_native()
        assert collected.height == 2
        assert "extra_col" in collected.columns


def test_iceberg_custom_namespace(
    iceberg_custom_ns_store: MetadataStore, test_features: dict[str, FeatureDefinition]
) -> None:
    """Verify custom namespace is used for table identifiers."""
    feature_cls = test_features["UpstreamFeatureA"]

    with iceberg_custom_ns_store.open("w") as store:
        store.write(
            feature_cls,
            pl.DataFrame(
                {
                    "sample_uid": [1],
                    "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h1"}],
                }
            ),
        )

        assert store.has_feature(feature_cls, check_fallback=False)
        assert iceberg_catalog(store).list_tables("custom_ns")
        assert ("metaxy",) not in iceberg_catalog(store).list_namespaces()


def test_iceberg_write_lazyframe(iceberg_store: MetadataStore, test_features: dict[str, FeatureDefinition]) -> None:
    """Verify lazy writes are materialized and round-trip correctly.

    The Map conversion path collects lazy frames to Arrow before appending, so a
    LazyFrame input is written and read back with the expected rows.
    """
    feature_cls = test_features["UpstreamFeatureA"]

    metadata_lazy = pl.LazyFrame(
        {
            "sample_uid": [1, 2, 3],
            "metaxy_provenance_by_field": [
                {"frames": "h1", "audio": "h1"},
                {"frames": "h2", "audio": "h2"},
                {"frames": "h3", "audio": "h3"},
            ],
        }
    )

    with iceberg_store.open("w") as store:
        store.write(feature_cls, metadata_lazy)

        result = store.read(feature_cls)
        assert result is not None
        df = collect_to_polars(result).sort("sample_uid")
        assert df["sample_uid"].to_list() == [1, 2, 3]


def test_iceberg_partitions_tables(
    iceberg_store: MetadataStore, partitioned_feature: type[BaseFeature], partitioned_rows: pl.DataFrame
) -> None:
    """A partitioned feature's table has an identity partition on each partition column."""
    from pyiceberg.transforms import IdentityTransform

    with iceberg_store.open("w"):
        iceberg_store.write(partitioned_feature, partitioned_rows)
        iceberg_store.write(partitioned_feature, partitioned_rows)
        table = iceberg_catalog(iceberg_store).load_table(
            iceberg_storage(iceberg_store).resolve(partitioned_feature.spec().key).identifier
        )

    spec = table.spec()
    assert [(table.schema().find_column_name(f.source_id), f.transform) for f in spec.fields] == [
        ("dataset", IdentityTransform())
    ]


def test_iceberg_partitions_tables_with_transforms(
    iceberg_store: MetadataStore,
    transform_partitioned_feature: type[BaseFeature],
    transform_partitioned_rows: pl.DataFrame,
) -> None:
    """Partition transforms become Iceberg partition transforms."""
    from pyiceberg.transforms import DayTransform, IdentityTransform

    with iceberg_store.open("w"):
        iceberg_store.write(transform_partitioned_feature, transform_partitioned_rows)
        table = iceberg_catalog(iceberg_store).load_table(
            iceberg_storage(iceberg_store).resolve(transform_partitioned_feature.spec().key).identifier
        )

    assert [(table.schema().find_column_name(f.source_id), f.transform) for f in table.spec().fields] == [
        ("dataset", IdentityTransform()),
        ("recorded_at", DayTransform()),
    ]
