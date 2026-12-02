"""Polars + Lance dataset tests."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
from metaxy import HashAlgorithm
from metaxy.ext.lance import LanceStorageConfig
from metaxy.ext.polars.engine import PolarsEngine
from metaxy.ext.polars.handlers.lance import PolarsLanceHandler
from metaxy.metadata_store import MetadataStore
from metaxy.models.feature_definition import FeatureDefinition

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


@pytest.mark.lance
@pytest.mark.polars
class TestPolarsLance(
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
            storage=LanceStorageConfig(location=str(tmp_path / "lance_store")),
            hash_algorithm=HashAlgorithm.XXHASH64,
        )


@pytest.fixture
def lance_store(tmp_path: Path) -> MetadataStore:
    return MetadataStore(engine=PolarsEngine(), storage=LanceStorageConfig(location=str(tmp_path / "lance")))


def test_polars_engine_serves_lance_with_the_lance_handler(lance_store: MetadataStore) -> None:
    storage = lance_store.storage
    assert isinstance(storage, LanceStorageConfig)

    assert isinstance(lance_store.engine.get_handler(storage), PolarsLanceHandler)


def test_lance_dataset_is_written_at_the_resolved_uri(
    lance_store: MetadataStore, test_features: dict[str, FeatureDefinition]
) -> None:
    import lance

    feature = test_features["UpstreamFeatureA"]
    with lance_store.open("w") as store:
        store.write(
            feature, pl.DataFrame({"sample_uid": [1], "metaxy_provenance_by_field": [{"frames": "h", "audio": "h"}]})
        )

    storage = lance_store.storage
    assert isinstance(storage, LanceStorageConfig)
    assert lance.dataset(storage.resolve(feature.spec.key).uri).count_rows() == 1
