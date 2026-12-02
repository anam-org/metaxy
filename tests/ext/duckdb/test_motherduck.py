"""Live MotherDuck integration tests.

Requires MOTHERDUCK_TOKEN environment variable. Skipped automatically when not set.
"""

import polars as pl
import pytest
from metaxy.ext.duckdb import DuckLakeAttachmentManager
from metaxy.ext.duckdb.engine import DuckDBEngine
from metaxy.ext.ducklake import DuckLakeConfig, DuckLakeStorageConfig
from metaxy.metadata_store import MetadataStore
from metaxy.models.feature_definition import FeatureDefinition
from metaxy.utils import collect_to_polars

from metaxy_testing import assert_metadata_frame_equal

pytestmark = pytest.mark.motherduck


def test_motherduck_direct_connection(motherduck_token: str, motherduck_database: str) -> None:
    """MetadataStore should connect to MotherDuck directly and list tables."""
    store = MetadataStore(engine=DuckDBEngine(f"md:{motherduck_database}?motherduck_token={motherduck_token}"))

    with store:
        raw_conn = store.engine.connection.con
        tables = raw_conn.execute("SHOW TABLES").fetchall()
        assert isinstance(tables, list)


def test_motherduck_ducklake_attachment(
    motherduck_ducklake_database: str,
    motherduck_region: str | None,
) -> None:
    """Fully managed MotherDuck DuckLake needs no statements besides the region."""
    config = DuckLakeConfig.model_validate(
        {
            "catalog": {
                "type": "motherduck",
                "database": motherduck_ducklake_database,
                "region": motherduck_region,
            },
            "alias": "md_lake",
        }
    )

    commands = DuckLakeAttachmentManager(config).preview_sql()
    expected = []
    if motherduck_region is not None:
        expected.append(f"SET s3_region='{motherduck_region}';")
    assert commands == expected


def test_motherduck_ducklake_write_read_roundtrip(
    test_features: dict[str, FeatureDefinition],
    motherduck_token: str,
    motherduck_ducklake_database: str,
    motherduck_region: str | None,
) -> None:
    """Write metadata to MotherDuck-backed DuckLake and read it back."""
    store = MetadataStore(
        engine=DuckDBEngine(f"md:?motherduck_token={motherduck_token}"),
        storage=DuckLakeStorageConfig(
            ducklake=DuckLakeConfig.model_validate(
                {
                    "catalog": {
                        "type": "motherduck",
                        "database": motherduck_ducklake_database,
                        "region": motherduck_region,
                    },
                }
            )
        ),
    )

    feature = test_features["UpstreamFeatureA"]
    payload = pl.DataFrame(
        {
            "sample_uid": [1, 2, 3],
            "metaxy_provenance_by_field": [
                {"frames": "hash_f1", "audio": "hash_a1"},
                {"frames": "hash_f2", "audio": "hash_a2"},
                {"frames": "hash_f3", "audio": "hash_a3"},
            ],
        }
    )

    with store.open("w"):
        store.write(feature, payload)
        result = collect_to_polars(store.read(feature))
        actual = result.sort("sample_uid").select(["sample_uid", "metaxy_provenance_by_field"])
        assert_metadata_frame_equal(actual, payload.sort("sample_uid"))
