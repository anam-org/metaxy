"""Shared fixtures for integration tests."""

import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Generator
from datetime import datetime
from typing import Any

import boto3
import polars as pl
import pytest
from metaxy import BaseFeature, FeatureSpec, MetadataStore, Partition
from metaxy.config import MetaxyConfig
from metaxy.models.feature import FeatureGraph
from pytest_cases import fixture, parametrize_with_cases

from tests.metadata_stores.shared.resolve_update import (
    FeatureGraphCases,
    FeaturePlanOutput,
    OptionalDependencyCases,
    RootFeatureCases,
)
from tests.metadata_stores.shared.versioning import FeaturePlanCases, FeaturePlanSequence


def _find_free_port() -> int:
    """Find a free port on the system."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        port = s.getsockname()[1]
    return port


# ============= S3 FIXTURES =============


@pytest.fixture(scope="session")
def s3_endpoint_url() -> Any:
    """Start a moto S3 server on a random free port.

    The server runs in a separate process: Polars holds the GIL while delta-rs waits
    for S3 responses, which deadlocks a server running in the test process.
    """
    port = _find_free_port()
    server = subprocess.Popen(
        [sys.executable, "-m", "moto.server", "-H", "127.0.0.1", "-p", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 30
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        if time.monotonic() > deadline:
            server.kill()
            raise RuntimeError(f"moto S3 server did not start on port {port}")
        time.sleep(0.1)
    yield f"http://127.0.0.1:{port}"
    server.terminate()
    server.wait()


@pytest.fixture(scope="function")
def s3_bucket_and_storage_options(
    s3_endpoint_url: str,
) -> tuple[str, dict[str, Any]]:
    """Creates a unique S3 bucket and provides storage_options."""
    bucket_name = f"test-bucket-{uuid.uuid4().hex[:8]}"
    access_key = "testing"
    secret_key = "testing"
    region = "us-east-1"

    s3_resource: Any = boto3.resource(
        "s3",
        endpoint_url=s3_endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region,
    )
    s3_resource.create_bucket(Bucket=bucket_name)

    storage_options = {
        "AWS_ACCESS_KEY_ID": access_key,
        "AWS_SECRET_ACCESS_KEY": secret_key,
        "AWS_ENDPOINT_URL": s3_endpoint_url,
        "AWS_REGION": region,
        "AWS_ALLOW_HTTP": "true",
        "AWS_S3_ALLOW_UNSAFE_RENAME": "true",
    }

    return (bucket_name, storage_options)


# ============= CONFIG FIXTURES =============


@pytest.fixture
def integration_config(config: MetaxyConfig, store: MetadataStore) -> MetaxyConfig:
    """Configure features for the integration store's hash algorithm."""
    return config.model_copy(update={"hash_algorithm": store.hash_algorithm})


@pytest.fixture(autouse=True)
def graph(integration_config: MetaxyConfig) -> Generator[FeatureGraph, None, None]:
    with integration_config.use(), FeatureGraph().use() as graph:
        yield graph


@pytest.fixture
def config_with_truncation(
    integration_config: MetaxyConfig,
    truncation_length: int | None,
) -> Generator[MetaxyConfig, None, None]:
    """Fixture that sets MetaxyConfig with hash_truncation_length.

    The test must be parametrized on truncation_length for this fixture to work.
    """
    config = integration_config.model_copy(update={"hash_truncation_length": truncation_length})

    with config.use():
        yield config


# ============= PARAMETRIZED CASE FIXTURES =============


@fixture
@parametrize_with_cases("root_feature", cases=RootFeatureCases)
def root_feature(root_feature: type[BaseFeature]) -> type[BaseFeature]:
    return root_feature


@fixture
@parametrize_with_cases("feature_plan_config", cases=FeatureGraphCases)
def feature_plan_config(feature_plan_config: FeaturePlanOutput) -> FeaturePlanOutput:
    return feature_plan_config


@fixture
@parametrize_with_cases("feature_plan_sequence", cases=FeaturePlanCases)
def feature_plan_sequence(feature_plan_sequence: FeaturePlanSequence) -> FeaturePlanSequence:
    return feature_plan_sequence


@fixture
@parametrize_with_cases("optional_dep_config", cases=OptionalDependencyCases)
def optional_dep_config(optional_dep_config: FeaturePlanOutput) -> FeaturePlanOutput:
    return optional_dep_config


@pytest.fixture
def partitioned_feature() -> Generator[type[BaseFeature], None, None]:
    """A feature partitioned by `dataset`, registered in an active graph."""
    with FeatureGraph().use():

        class Partitioned(
            BaseFeature,
            spec=FeatureSpec(key=["test_partitions", "chunk"], id_columns=["chunk_id"], partitions=["dataset"]),
        ):
            chunk_id: str
            dataset: str

        yield Partitioned


@pytest.fixture
def partitioned_rows() -> pl.DataFrame:
    """Rows of `partitioned_feature` in the `needle` and `other` partitions."""
    return pl.DataFrame(
        {
            "chunk_id": ["c1", "c2"],
            "dataset": ["needle", "other"],
            "metaxy_provenance_by_field": [{"default": "h1"}, {"default": "h2"}],
        }
    )


@pytest.fixture
def transform_partitioned_feature() -> Generator[type[BaseFeature], None, None]:
    """A feature partitioned by `dataset` and by the day of `recorded_at`, registered in an active graph."""
    with FeatureGraph().use():

        class TransformPartitioned(
            BaseFeature,
            spec=FeatureSpec(
                key=["test_partitions", "recording"],
                id_columns=["chunk_id"],
                partitions=["dataset", Partition(name="day", column="recorded_at", transform="day")],
            ),
        ):
            chunk_id: str
            dataset: str
            recorded_at: datetime

        yield TransformPartitioned


@pytest.fixture
def transform_partitioned_rows() -> pl.DataFrame:
    """Rows of `transform_partitioned_feature` on two days."""
    return pl.DataFrame(
        {
            "chunk_id": ["c1", "c2"],
            "dataset": ["needle", "needle"],
            "recorded_at": [datetime(2026, 11, 29, 10), datetime(2026, 11, 30, 10)],
            "metaxy_provenance_by_field": [{"default": "h1"}, {"default": "h2"}],
        }
    )
