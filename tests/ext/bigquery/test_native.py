"""BigQuery-specific tests that don't apply to other stores."""

from datetime import UTC, date, datetime
from unittest.mock import MagicMock, Mock, patch

import ibis
import polars as pl
import pyarrow as pa
import pytest
import sqlglot
from metaxy import BaseFeature, FeatureSpec, MetaxyConfig, Partition
from metaxy.ext.bigquery.connectors.native import BigQueryTableConnector
from metaxy.ext.bigquery.engine import BigQueryEngine
from metaxy.metadata_store import MetadataStore
from metaxy.metadata_store.table_ref import SQLTableRef
from metaxy.models.constants import (
    METAXY_DELETED_AT,
    METAXY_FEATURE_VERSION,
    METAXY_MATERIALIZATION_ID,
    METAXY_UPDATED_AT,
)
from metaxy.models.feature import FeatureGraph
from metaxy.versioning.types import HashAlgorithm
from metaxy_testing.models import SampleFeature


def bigquery_engine(store: MetadataStore) -> BigQueryEngine:
    """The BigQuery query engine of `store`."""
    assert isinstance(store.engine, BigQueryEngine)
    return store.engine


@pytest.fixture
def mock_bigquery_connection():
    """Mock BigQuery connection for testing without actual BigQuery instance."""
    with patch("ibis.bigquery") as mock_bq:
        mock_conn = MagicMock()
        mock_conn.list_tables.return_value = []
        mock_conn.table = MagicMock()
        mock_bq.connect.return_value = mock_conn
        yield mock_conn


def test_bigquery_initialization_with_project_dataset():
    """Test BigQuery store initialization with project and dataset."""
    store = MetadataStore(engine=BigQueryEngine("test-project", dataset_id="test_dataset"))

    assert bigquery_engine(store).project_id == "test-project"
    assert bigquery_engine(store).dataset_id == "test_dataset"


def test_bigquery_initialization_with_credentials_path():
    """Test BigQuery store initialization with credentials path."""
    with patch("google.oauth2.service_account.Credentials.from_service_account_file") as mock_creds:
        mock_creds_instance = Mock()
        mock_creds.return_value = mock_creds_instance

        _ = MetadataStore(
            engine=BigQueryEngine("test-project", dataset_id="test_dataset", credentials_path="/path/to/creds.json")
        )

        # Verify credentials were loaded using the recommended method
        mock_creds.assert_called_once_with(
            "/path/to/creds.json",
            scopes=["https://www.googleapis.com/auth/bigquery"],
        )


def test_bigquery_initialization_with_invalid_credentials_path():
    """Test BigQuery store initialization with invalid credentials path."""
    with patch("google.oauth2.service_account.Credentials.from_service_account_file") as mock_creds:
        # Simulate file not found
        mock_creds.side_effect = FileNotFoundError("File not found")

        with pytest.raises(FileNotFoundError, match="Service account credentials file not found"):
            MetadataStore(
                engine=BigQueryEngine(
                    "test-project", dataset_id="test_dataset", credentials_path="/nonexistent/creds.json"
                )
            )

        # Simulate invalid JSON format
        mock_creds.side_effect = ValueError("Invalid JSON")

        with pytest.raises(ValueError, match="Invalid service account credentials file"):
            MetadataStore(
                engine=BigQueryEngine("test-project", dataset_id="test_dataset", credentials_path="/invalid/creds.json")
            )


def test_bigquery_initialization_with_connection_params():
    """Test BigQuery store initialization with connection_params."""
    store = MetadataStore(
        engine=BigQueryEngine(
            connection_params={
                "project_id": "test-project",
                "dataset_id": "test_dataset",
                "location": "US",
            }
        )
    )

    assert bigquery_engine(store).project_id == "test-project"
    assert bigquery_engine(store).dataset_id == "test_dataset"


def test_bigquery_initialization_missing_project():
    """Test that initialization fails without project_id."""
    with pytest.raises(ValueError, match="Must provide either project_id"):
        MetadataStore(engine=BigQueryEngine(dataset_id="test_dataset"))


def test_bigquery_hash_algorithms():
    """Test that BigQuery supports FARMHASH, MD5 and SHA256 hash algorithms."""
    store = MetadataStore(engine=BigQueryEngine("test-project", dataset_id="test_dataset"))

    # Should support FARMHASH (default)
    assert store.hash_algorithm == HashAlgorithm.MD5


def test_bigquery_display_string():
    """Test display string generation for BigQuery store."""
    store = MetadataStore(engine=BigQueryEngine("test-project", dataset_id="test_dataset"))

    display = store.display()
    assert display
    assert "test-project" in display


def test_bigquery_location_parameter():
    """Test BigQuery store with location parameter."""
    store = MetadataStore(engine=BigQueryEngine("test-project", dataset_id="test_dataset", location="EU"))

    # Verify location is passed to connection params
    assert bigquery_engine(store).connection_params.get("location") == "EU"


def test_bigquery_config_instantiation():
    """Test instantiating BigQuery store via MetaxyConfig."""
    from metaxy.config import MetaxyConfig, StoreConfig

    config = MetaxyConfig(
        stores={
            "bigquery_store": StoreConfig(
                engine={
                    "type": "metaxy.ext.bigquery.engine.BigQueryEngine",
                    "project_id": "test-project",
                    "dataset_id": "test_dataset",
                }
            )
        }
    )

    store = config.get_store("bigquery_store")
    assert isinstance(store, MetadataStore)
    assert bigquery_engine(store).project_id == "test-project"
    assert bigquery_engine(store).dataset_id == "test_dataset"


def test_bigquery_config_with_hash_algorithm():
    """Test BigQuery store config with specific hash algorithm."""
    from metaxy.config import MetaxyConfig, StoreConfig

    # BigQuery keeps its backend-specific MD5 default when no hash algorithm is configured.
    config_default = MetaxyConfig(
        stores={
            "bigquery_store": StoreConfig(
                engine={
                    "type": "metaxy.ext.bigquery.engine.BigQueryEngine",
                    "project_id": "test-project",
                    "dataset_id": "test_dataset",
                }
            )
        }
    )

    store_default = config_default.get_store("bigquery_store")
    assert isinstance(store_default, MetadataStore)
    assert store_default.hash_algorithm == HashAlgorithm.MD5

    config_farmhash = MetaxyConfig(
        stores={
            "bigquery_store": StoreConfig(
                engine={
                    "type": "metaxy.ext.bigquery.engine.BigQueryEngine",
                    "project_id": "test-project",
                    "dataset_id": "test_dataset",
                },
                hash_algorithm="farmhash",
            )
        }
    )

    store_farmhash = config_farmhash.get_store("bigquery_store")
    assert isinstance(store_farmhash, MetadataStore)
    assert store_farmhash.hash_algorithm == HashAlgorithm.FARMHASH

    # Test explicit MD5
    config_md5 = MetaxyConfig(
        stores={
            "bigquery_store": StoreConfig(
                engine={
                    "type": "metaxy.ext.bigquery.engine.BigQueryEngine",
                    "project_id": "test-project",
                    "dataset_id": "test_dataset",
                },
                hash_algorithm="md5",
            )
        }
    )

    store_md5 = config_md5.get_store("bigquery_store")
    assert isinstance(store_md5, MetadataStore)
    assert store_md5.hash_algorithm == HashAlgorithm.MD5


def test_bigquery_config_with_fallback_stores():
    """Test BigQuery store config with fallback stores."""
    from metaxy.config import MetaxyConfig, StoreConfig

    config = MetaxyConfig(
        stores={
            "dev": StoreConfig(
                engine={
                    "type": "metaxy.ext.bigquery.engine.BigQueryEngine",
                    "project_id": "dev-project",
                    "dataset_id": "dev_dataset",
                },
                fallback_stores=["prod"],
            ),
            "prod": StoreConfig(
                engine={
                    "type": "metaxy.ext.bigquery.engine.BigQueryEngine",
                    "project_id": "prod-project",
                    "dataset_id": "prod_dataset",
                }
            ),
        }
    )

    dev_store = config.get_store("dev")
    assert isinstance(dev_store, MetadataStore)
    assert len(dev_store.fallback_stores) == 1
    assert isinstance(dev_store.fallback_stores[0], MetadataStore)


@pytest.mark.integration
def test_bigquery_table_operations(
    mock_bigquery_connection: MagicMock, test_graph: FeatureGraph, test_features: dict[str, type[SampleFeature]]
):
    """Test BigQuery table operations with mocked connection.

    This test would require actual BigQuery connection in integration tests.
    """
    with patch("ibis.bigquery.connect", return_value=mock_bigquery_connection):
        with MetadataStore(engine=BigQueryEngine("test-project", dataset_id="test_dataset")).open("w") as store:
            # Mock the write operation
            store._write_feature = MagicMock()

            metadata = pl.DataFrame(
                {
                    "sample_uid": [1, 2, 3],
                    "metaxy_provenance_by_field": [
                        {"frames": "h1", "audio": "h1"},
                        {"frames": "h2", "audio": "h2"},
                        {"frames": "h3", "audio": "h3"},
                    ],
                }
            )
            store.write(test_features["UpstreamFeatureA"], metadata)

            # Verify write was called with correct table name
            assert store._write_feature.called
            call_args = store._write_feature.call_args[0]
            assert call_args[0].table_name == "test_stores__upstream_a"


@pytest.fixture
def bigquery_connector() -> BigQueryTableConnector:
    return BigQueryTableConnector()


@pytest.fixture
def time_rows() -> pa.Table:
    """Rows with a date, a timestamp with a time zone, a naive timestamp, and a string column."""
    return pa.table(
        {
            "day": pa.array([date(2026, 11, 30)]),
            "at": pa.array([datetime(2026, 11, 30, 10, tzinfo=UTC)]),
            "local": pa.array([datetime(2026, 11, 30, 10)]),
            "dataset": pa.array(["a"]),
        }
    )


@pytest.fixture
def count_feature(request: pytest.FixtureRequest, graph: FeatureGraph) -> type[BaseFeature]:
    """A feature with the ID column `sample`. A true parameter partitions it by `day`."""

    class Sample(
        BaseFeature,
        spec=FeatureSpec(key="samples", id_columns=["sample"], partitions=["day"] if request.param else []),
    ):
        sample: object
        day: date

    return Sample


@pytest.fixture
def count_rows(request: pytest.FixtureRequest, count_feature: type[BaseFeature]) -> pa.Table:
    """Three rows whose `sample` values are the parameter.

    The run `target` wrote the first two rows on different days. Another run wrote the last row.
    """
    return pa.table(
        {
            "sample": request.param,
            "day": [date(2026, 1, n) for n in (1, 2, 1)],
            METAXY_FEATURE_VERSION: [count_feature.feature_version()] * 3,
            METAXY_MATERIALIZATION_ID: ["target", "target", "other"],
            METAXY_UPDATED_AT: [datetime(2026, 1, n, tzinfo=UTC) for n in (1, 2, 3)],
            METAXY_DELETED_AT: pa.nulls(3, type=pa.timestamp("us", tz="UTC")),
        }
    )


@pytest.mark.parametrize(
    ("count_rows", "expect_join"),
    [
        pytest.param([None, None, 2], True, id="nullable-integer"),
        pytest.param([[1], [1], [2]], False, id="array"),
        pytest.param([{"n": 1}, {"n": 1}, {"n": 2}], False, id="struct"),
    ],
    indirect=["count_rows"],
)
@pytest.mark.parametrize("count_feature", [False, True], ids=["unpartitioned", "partitioned"], indirect=True)
def test_bigquery_materialization_count(
    mock_bigquery_connection: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    count_feature: type[BaseFeature],
    count_rows: pa.Table,
    expect_join: bool,
) -> None:
    mock_bigquery_connection.table.return_value = ibis.memtable(count_rows)
    queries = []
    to_pyarrow = ibis.Table.to_pyarrow

    def collect(query: ibis.Table) -> pa.Table:
        queries.append(sqlglot.parse_one(ibis.to_sql(query, dialect="bigquery"), read="bigquery"))
        return to_pyarrow(query)

    monkeypatch.setattr(ibis.Table, "to_pyarrow", collect)
    with MetaxyConfig(sync=False).use(), MetadataStore(engine=BigQueryEngine("test-project")) as store:
        assert store._count_materialization_rows(count_feature, "target", distinct_samples=True) == 1

    [query] = queries
    assert (query.find(sqlglot.exp.Join) is not None) == expect_join
    assert (query.find(sqlglot.exp.NullSafeEQ) is not None) == expect_join
    assert query.find(sqlglot.exp.Exists) is None
    assert query.find(sqlglot.exp.Window) is None


def test_bigquery_engine_uses_bigquery_connector() -> None:
    engine = BigQueryEngine(project_id="test-project", dataset_id="test_dataset")

    assert isinstance(engine.get_connector(engine.native_storage()), BigQueryTableConnector)


@pytest.mark.parametrize(
    ("partition", "key"),
    [
        (Partition(name="day"), "`day`"),
        (Partition(name="day", transform="day"), "`day`"),
        (Partition(name="day", transform="month"), "DATE_TRUNC(`day`, MONTH)"),
        (Partition(name="at", transform="hour"), "TIMESTAMP_TRUNC(`at`, HOUR)"),
        (Partition(name="local", transform="year"), "DATETIME_TRUNC(`local`, YEAR)"),
    ],
)
def test_bigquery_creates_partitioned_tables(
    bigquery_connector: BigQueryTableConnector, time_rows: pa.Table, partition: Partition, key: str
) -> None:
    conn = MagicMock()
    table_ref = SQLTableRef(table_name="chunk", database="test-project.test_dataset")

    bigquery_connector.create_table(conn, table_ref, time_rows, partitions=[partition])

    [sql] = conn.raw_sql.call_args.args
    assert sql.startswith("CREATE TABLE `test-project`.`test_dataset`.`chunk` (`day` DATE, ")
    assert sql.endswith(f") PARTITION BY {key}")
    sqlglot.parse_one(sql, read="bigquery")
    conn.insert.assert_called_once_with("chunk", obj=time_rows, database="test-project.test_dataset")


@pytest.mark.parametrize(
    ("partitions", "match"),
    [
        ([Partition(name="day"), Partition(name="dataset")], "support one partition"),
        ([Partition(name="dataset")], "cannot partition by the identity of column 'dataset'"),
        ([Partition(name="at")], "cannot partition by the identity of column 'at'"),
        ([Partition(name="day", transform="hour")], "cannot partition by the hour of column 'day'"),
    ],
)
def test_bigquery_rejects_unsupported_partitions(
    bigquery_connector: BigQueryTableConnector, time_rows: pa.Table, partitions: list[Partition], match: str
) -> None:
    conn = MagicMock()

    with pytest.raises(ValueError, match=match):
        bigquery_connector.create_table(conn, SQLTableRef(table_name="chunk"), time_rows, partitions=partitions)
    conn.raw_sql.assert_not_called()
