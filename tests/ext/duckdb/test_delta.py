"""DuckDB reading Delta Lake tables as fallback storage."""

from __future__ import annotations

import uuid
from collections.abc import Generator
from pathlib import Path

import boto3
import narwhals as nw
import polars as pl
import pytest
from metaxy import FeatureGraph, HashAlgorithm
from metaxy.ext.delta import DeltaStorageConfig
from metaxy.ext.duckdb import DuckDBDeltaReader
from metaxy.ext.duckdb.engine import DuckDBEngine
from metaxy.ext.polars.engine import PolarsEngine
from metaxy.metadata_store import MetadataStore, ReadOnlyStorageError
from metaxy.models.constants import METAXY_PROVENANCE_BY_FIELD
from metaxy.models.feature_definition import FeatureDefinition
from metaxy.utils import collect_to_polars
from metaxy_testing.services import dagger_service, service_image

pytestmark = [pytest.mark.duckdb, pytest.mark.delta]

RUSTFS_ACCESS_KEY = "metaxy-access-key"
RUSTFS_SECRET_KEY = "metaxy-secret-key"


def upstream_metadata(sample_uids: list[int]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "sample_uid": sample_uids,
            METAXY_PROVENANCE_BY_FIELD: [{"frames": f"f{uid}", "audio": f"a{uid}"} for uid in sample_uids],
        }
    )


@pytest.fixture
def upstream(test_features: dict[str, FeatureDefinition]) -> FeatureDefinition:
    return test_features["UpstreamFeatureA"]


@pytest.fixture
def downstream(test_features: dict[str, FeatureDefinition]) -> FeatureDefinition:
    return test_features["DownstreamFeature"]


@pytest.fixture
def local_delta(tmp_path: Path) -> DeltaStorageConfig:
    return DeltaStorageConfig(location=str(tmp_path / "delta"))


def write_upstream(delta: DeltaStorageConfig, upstream: FeatureDefinition, sample_uids: list[int]) -> None:
    """Write `upstream` rows to `delta` with the Polars engine, which writes Delta Lake tables."""
    store = MetadataStore(engine=PolarsEngine(), storage=delta, hash_algorithm=HashAlgorithm.XXHASH64)
    with store.open("w"):
        store.write(upstream, upstream_metadata(sample_uids))


def duckdb_store(delta: DeltaStorageConfig) -> MetadataStore:
    """A DuckDB store that writes its own tables and reads `delta` as a fallback storage."""
    return MetadataStore(
        engine=DuckDBEngine(database=":memory:"),
        fallback_storage=[delta],
        hash_algorithm=HashAlgorithm.XXHASH64,
        auto_create_tables=True,
    )


def test_reads_delta_tables(local_delta: DeltaStorageConfig, upstream: FeatureDefinition) -> None:
    write_upstream(local_delta, upstream, [1, 2, 3])

    with duckdb_store(local_delta) as store:
        assert store.has_feature(upstream)
        rows = collect_to_polars(store.read(upstream, filters=[nw.col("sample_uid") > 1], columns=["sample_uid"]))

    assert sorted(rows["sample_uid"].to_list()) == [2, 3]


def test_reads_map_and_utc_timestamp_columns(local_delta: DeltaStorageConfig, upstream: FeatureDefinition) -> None:
    write_upstream(local_delta, upstream, [1])

    with duckdb_store(local_delta) as store:
        rows = collect_to_polars(store.read(upstream))

    assert rows.schema[METAXY_PROVENANCE_BY_FIELD] == pl.Map(pl.String, pl.String)
    assert rows.schema["metaxy_created_at"] == pl.Datetime("us", "UTC")
    assert rows[METAXY_PROVENANCE_BY_FIELD].to_list() == [{"frames": "f1", "audio": "a1"}]


def test_resolves_downstream_from_upstream_in_delta(
    local_delta: DeltaStorageConfig,
    test_graph: FeatureGraph,
    upstream: FeatureDefinition,
    downstream: FeatureDefinition,
) -> None:
    write_upstream(local_delta, upstream, [1, 2])

    with test_graph.use(), duckdb_store(local_delta).open("w") as store:
        increment = store.resolve_update(downstream)
        assert sorted(collect_to_polars(increment.new)["sample_uid"].to_list()) == [1, 2]
        store.write(downstream, increment.new)
        assert len(store.resolve_update(downstream).new) == 0


def test_missing_delta_table_is_not_found(local_delta: DeltaStorageConfig, upstream: FeatureDefinition) -> None:
    with duckdb_store(local_delta) as store:
        assert not store.has_feature(upstream)


def test_delta_cannot_be_the_primary_storage(local_delta: DeltaStorageConfig) -> None:
    with pytest.raises(ReadOnlyStorageError, match="DuckDBDeltaReader only reads DeltaStorageConfig"):
        MetadataStore(engine=DuckDBEngine(database=":memory:"), storage=local_delta)


def test_secret_sql_maps_the_storage_options() -> None:
    storage = DeltaStorageConfig(
        location="s3://bucket/metaxy",
        storage_options={
            "AWS_ENDPOINT_URL": "http://minio:9000",
            "aws_access_key_id": "key",
            "AWS_SECRET_ACCESS_KEY": "it's",
            "AWS_REGION": "eu-central-1",
        },
    )

    sql = DuckDBDeltaReader().secret_sql(storage)

    assert sql.startswith("CREATE OR REPLACE SECRET metaxy_delta_")
    assert sql.endswith(
        "(TYPE s3, USE_SSL false, KEY_ID 'key', SECRET 'it''s', REGION 'eu-central-1', "
        "ENDPOINT 'minio:9000', URL_STYLE 'path', SCOPE 's3://bucket')"
    )


def test_secret_sql_uses_the_credential_chain_without_keys() -> None:
    storage = DeltaStorageConfig(location="s3://bucket/metaxy")

    assert DuckDBDeltaReader().secret_sql(storage).endswith("(TYPE s3, PROVIDER credential_chain, SCOPE 's3://bucket')")


@pytest.fixture(scope="module")
def rustfs_port(pytestconfig: pytest.Config) -> Generator[int]:
    """The localhost port of a RustFS server, run as a Dagger service."""
    image = service_image("rustfs", pytestconfig.rootpath / "tests.toml")
    env = {"RUSTFS_ACCESS_KEY": RUSTFS_ACCESS_KEY, "RUSTFS_SECRET_KEY": RUSTFS_SECRET_KEY}
    with dagger_service(image, [9000], env=env) as ports:
        yield ports[9000]


@pytest.fixture
def s3_delta(rustfs_port: int) -> DeltaStorageConfig:
    """A Delta Lake storage in a new RustFS bucket."""
    bucket = f"metaxy-{uuid.uuid4().hex[:12]}"
    endpoint = f"http://127.0.0.1:{rustfs_port}"
    boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=RUSTFS_ACCESS_KEY,
        aws_secret_access_key=RUSTFS_SECRET_KEY,
        region_name="us-east-1",
    ).create_bucket(Bucket=bucket)
    return DeltaStorageConfig(
        location=f"s3://{bucket}/metaxy",
        storage_options={
            "AWS_ENDPOINT_URL": endpoint,
            "AWS_ACCESS_KEY_ID": RUSTFS_ACCESS_KEY,
            "AWS_SECRET_ACCESS_KEY": RUSTFS_SECRET_KEY,
            "AWS_REGION": "us-east-1",
            "AWS_ALLOW_HTTP": "true",
        },
    )


def test_reads_delta_tables_in_s3(s3_delta: DeltaStorageConfig, upstream: FeatureDefinition) -> None:
    write_upstream(s3_delta, upstream, [1, 2])

    with duckdb_store(s3_delta) as store:
        assert store.has_feature(upstream)
        assert sorted(collect_to_polars(store.read(upstream))["sample_uid"].to_list()) == [1, 2]
