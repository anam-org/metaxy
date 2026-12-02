"""ClickHouse with Delta Lake tables in S3-compatible object storage (RustFS)."""

import uuid
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import boto3
import clickhouse_connect
import pytest
from metaxy import FeatureDefinition, HashAlgorithm
from metaxy.ext.clickhouse import ClickHouseDeltaHandler
from metaxy.ext.clickhouse.engine import ClickHouseEngine
from metaxy.ext.delta import DeltaStorageConfig, DeltaTableIdentifier
from metaxy.metadata_store import MetadataStore
from metaxy_testing.services import dagger_services, service_image, service_pipeline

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


@dataclass(frozen=True)
class DeltaServices:
    """The localhost ports of a ClickHouse server and of the RustFS server that it reaches at `rustfs:9000`."""

    clickhouse_port: int
    rustfs_port: int


@pytest.fixture(scope="session")
def delta_services(pytestconfig: pytest.Config) -> Generator[DeltaServices]:
    """ClickHouse and RustFS for the test session, run as Dagger services in one session.

    Skips when the server is older than ClickHouse 26.7, which cannot write Delta Lake tables.
    """
    config_path = pytestconfig.rootpath / "tests.toml"
    rustfs = service_pipeline(
        service_image("rustfs", config_path),
        [9000],
        env={"RUSTFS_ACCESS_KEY": RUSTFS_ACCESS_KEY, "RUSTFS_SECRET_KEY": RUSTFS_SECRET_KEY},
    )
    clickhouse = service_pipeline(
        service_image("clickhouse", config_path),
        [8123],
        env={"CLICKHOUSE_SKIP_USER_SETUP": "1"},
        bindings={RUSTFS_HOST: rustfs},
    )
    with dagger_services(
        {"clickhouse": (clickhouse, [8123]), RUSTFS_HOST: (rustfs, [9000])},
        forwarder_image=service_image("socat", config_path),
    ) as ports:
        services = DeltaServices(clickhouse_port=ports["clickhouse"][8123], rustfs_port=ports[RUSTFS_HOST][9000])
        version = clickhouse_connect.get_client(host="127.0.0.1", port=services.clickhouse_port).server_version
        if tuple(int(part) for part in version.split(".")[:2]) < (26, 7):
            pytest.skip(f"Delta Lake storage requires ClickHouse 26.7, got {version}")
        yield services


@pytest.fixture
def delta_storage(delta_services: DeltaServices) -> DeltaStorageConfig:
    """A Delta Lake storage in a new RustFS bucket at `http://rustfs:9000`.

    ClickHouse reaches this endpoint through its service binding. The test process reaches it through the forwarded
    port of RustFS, which it uses as an HTTP proxy, because RustFS serves proxied requests.
    """
    bucket = f"metaxy-{uuid.uuid4().hex[:12]}"
    local_endpoint = f"http://127.0.0.1:{delta_services.rustfs_port}"
    boto3.client(
        "s3",
        endpoint_url=local_endpoint,
        aws_access_key_id=RUSTFS_ACCESS_KEY,
        aws_secret_access_key=RUSTFS_SECRET_KEY,
        region_name="us-east-1",
    ).create_bucket(Bucket=bucket)
    return DeltaStorageConfig(
        location=f"s3://{bucket}/metaxy",
        storage_options={
            "AWS_ENDPOINT_URL": f"http://{RUSTFS_HOST}:9000",
            "proxy_url": local_endpoint,
            "AWS_ACCESS_KEY_ID": RUSTFS_ACCESS_KEY,
            "AWS_SECRET_ACCESS_KEY": RUSTFS_SECRET_KEY,
            "AWS_REGION": "us-east-1",
            "AWS_ALLOW_HTTP": "true",
        },
    )


@pytest.fixture
def clickhouse_delta_store(delta_services: DeltaServices, delta_storage: DeltaStorageConfig) -> MetadataStore:
    return MetadataStore(
        engine=ClickHouseEngine(f"clickhouse://127.0.0.1:{delta_services.clickhouse_port}/default"),
        storage=delta_storage,
        hash_algorithm=HashAlgorithm.XXHASH64,
    )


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

    def cleanup_feature(self, store: MetadataStore, feature: FeatureDefinition) -> None:
        """Delete the objects of the Delta table, so its schema can change between iterations.

        A Delta table keeps its schema after its rows are deleted.
        """
        storage = store.storage
        assert isinstance(storage, DeltaStorageConfig)
        location = urlsplit(str(storage.resolve(feature.spec.key).uri))
        bucket = boto3.resource(
            "s3",
            endpoint_url=storage.storage_options["proxy_url"],
            aws_access_key_id=RUSTFS_ACCESS_KEY,
            aws_secret_access_key=RUSTFS_SECRET_KEY,
            region_name="us-east-1",
        ).Bucket(location.netloc)
        bucket.objects.filter(Prefix=location.path.lstrip("/")).delete()


def test_table_function_uses_the_storage_endpoint() -> None:
    table_id = DeltaTableIdentifier(
        uri="s3://bucket/metaxy/feature.delta",
        storage_options={
            "AWS_ENDPOINT_URL": "http://minio:9000/",
            "aws_access_key_id": "key",
            "AWS_SECRET_ACCESS_KEY": "it's",
        },
    )

    assert ClickHouseDeltaHandler().table_function(table_id) == (
        "deltaLake('http://minio:9000/bucket/metaxy/feature.delta/', 'key', 'it\\'s')"
    )


def test_table_function_without_endpoint_or_credentials() -> None:
    table_id = DeltaTableIdentifier(uri="s3://bucket/metaxy/feature.delta")

    assert ClickHouseDeltaHandler().table_function(table_id) == (
        "deltaLake('https://bucket.s3.amazonaws.com/metaxy/feature.delta/')"
    )


def test_open_rejects_local_delta_tables(delta_services: DeltaServices, tmp_path: Path) -> None:
    store = MetadataStore(
        engine=ClickHouseEngine(f"clickhouse://127.0.0.1:{delta_services.clickhouse_port}/default"),
        storage=DeltaStorageConfig(location=str(tmp_path)),
    )

    with pytest.raises(ValueError, match="ClickHouse can only read Delta Lake tables in S3"), store.open("w"):
        pass
