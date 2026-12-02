"""ClickHouse with Delta Lake tables in S3-compatible object storage (RustFS)."""

import uuid
from collections.abc import Generator
from typing import Any

import boto3
import clickhouse_connect
import pytest
from metaxy import HashAlgorithm
from metaxy.ext.clickhouse import ClickHouseDeltaHandler
from metaxy.ext.clickhouse.engine import ClickHouseEngine
from metaxy.ext.polars.handlers.delta import DeltaStorageConfig, DeltaTableIdentifier
from metaxy.metadata_store import MetadataStore
from metaxy_testing.services import dagger_service, service_image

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

RUSTFS_ACCESS_KEY = "metaxy-access-key"
RUSTFS_SECRET_KEY = "metaxy-secret-key"
# The hostname under which the ClickHouse service reaches RustFS.
RUSTFS_HOST = "rustfs"


@pytest.fixture(scope="session")
def rustfs_port(pytestconfig: pytest.Config) -> Generator[int]:
    """The localhost port of a RustFS server for the test session, run as a Dagger service."""
    image = service_image("rustfs", pytestconfig.rootpath / "tests.toml")
    env = {"RUSTFS_ACCESS_KEY": RUSTFS_ACCESS_KEY, "RUSTFS_SECRET_KEY": RUSTFS_SECRET_KEY}
    with dagger_service(image, [9000], env=env) as ports:
        yield ports[9000]


@pytest.fixture(scope="session")
def clickhouse_delta_port(pytestconfig: pytest.Config, rustfs_port: int) -> Generator[int]:
    """The localhost HTTP port of a ClickHouse server that reaches RustFS at `rustfs:9000`.

    Skips when the server is older than ClickHouse 26.7, which cannot write Delta Lake tables.
    """
    image = service_image("clickhouse", pytestconfig.rootpath / "tests.toml")
    with dagger_service(
        image,
        [8123],
        env={"CLICKHOUSE_SKIP_USER_SETUP": "1"},
        host_bindings={RUSTFS_HOST: (9000, rustfs_port)},
    ) as ports:
        version = clickhouse_connect.get_client(host="127.0.0.1", port=ports[8123]).server_version
        if tuple(int(part) for part in version.split(".")[:2]) < (26, 7):
            pytest.skip(f"Delta Lake storage requires ClickHouse 26.7, got {version}")
        yield ports[8123]


@pytest.fixture
def delta_storage(rustfs_port: int) -> DeltaStorageConfig:
    """A Delta Lake storage in a new RustFS bucket, as the test process reaches it."""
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


@pytest.fixture
def clickhouse_delta_store(clickhouse_delta_port: int, delta_storage: DeltaStorageConfig) -> MetadataStore:
    engine = ClickHouseEngine(
        f"clickhouse://127.0.0.1:{clickhouse_delta_port}/default",
        handlers=[ClickHouseDeltaHandler(endpoint_url=f"http://{RUSTFS_HOST}:9000")],
    )
    return MetadataStore(engine=engine, storage=delta_storage, hash_algorithm=HashAlgorithm.XXHASH64)


@pytest.mark.ibis
@pytest.mark.native
@pytest.mark.clickhouse
@pytest.mark.delta
class TestClickHouseDelta(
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
    def store(self, clickhouse_delta_store: MetadataStore) -> MetadataStore:
        return clickhouse_delta_store


def test_table_function_uses_the_handler_endpoint() -> None:
    table_id = DeltaTableIdentifier(
        uri="s3://bucket/metaxy/feature.delta",
        storage_options={
            "AWS_ENDPOINT_URL": "http://127.0.0.1:9000",
            "aws_access_key_id": "key",
            "AWS_SECRET_ACCESS_KEY": "it's",
        },
    )

    assert ClickHouseDeltaHandler(endpoint_url="http://minio:9000/").table_function(table_id) == (
        "deltaLake('http://minio:9000/bucket/metaxy/feature.delta/', 'key', 'it\\'s')"
    )


def test_table_function_without_endpoint_or_credentials() -> None:
    table_id = DeltaTableIdentifier(uri="s3://bucket/metaxy/feature.delta")

    assert ClickHouseDeltaHandler().table_function(table_id) == (
        "deltaLake('https://bucket.s3.amazonaws.com/metaxy/feature.delta/')"
    )


def test_open_rejects_local_delta_tables(clickhouse_db: str, tmp_path: Any) -> None:
    store = MetadataStore(engine=ClickHouseEngine(clickhouse_db), storage=DeltaStorageConfig(location=str(tmp_path)))

    with pytest.raises(ValueError, match="ClickHouse can only read Delta Lake tables in S3"), store.open("w"):
        pass
