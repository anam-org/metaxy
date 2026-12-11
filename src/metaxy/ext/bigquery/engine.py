"""BigQuery query engine using Ibis."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from metaxy._decorators import public
from metaxy.ext.ibis.engine import IbisEngine
from metaxy.metadata_store.connector import ReadOnlyConnector
from metaxy.versioning.types import HashAlgorithm

if TYPE_CHECKING:
    from ibis.backends.bigquery import Backend as BigQueryBackend


@public
class BigQueryEngine(IbisEngine["BigQueryBackend"]):
    """Query engine for BigQuery backends using Ibis.

    Example:
        ```toml title="metaxy.toml"
        [stores.dev.engine]
        type = "metaxy.ext.bigquery.engine.BigQueryEngine"
        project_id = "my-project"
        dataset_id = "my_dataset"
        credentials_path = "/path/to/service-account.json"
        ```

    Args:
        project_id: Google Cloud project ID that contains the dataset.
        dataset_id: BigQuery dataset that stores the metadata tables.
        credentials_path: Path to a service account JSON file.
        credentials: Google Cloud credentials object.
        location: Default location of BigQuery resources, for example `US` or `EU`.
        connection_params: Ibis connection parameters. If set, the other connection arguments are ignored.
        keep_connection_open: Whether the connection stays open after the store closes. See
            [`IbisEngine`][metaxy.ext.ibis.engine.IbisEngine].
    """

    def __init__(
        self,
        project_id: str | None = None,
        dataset_id: str | None = None,
        *,
        credentials_path: str | None = None,
        credentials: Any | None = None,
        location: str | None = None,
        connection_params: dict[str, Any] | None = None,
        keep_connection_open: bool = False,
    ) -> None:
        if connection_params is None:
            connection_params = _build_bigquery_connection_params(
                project_id=project_id,
                dataset_id=dataset_id,
                credentials_path=credentials_path,
                credentials=credentials,
                location=location,
            )

        if "project_id" not in connection_params and project_id is None:
            raise ValueError(
                "Must provide either project_id or connection_params with project_id. Example: project_id='my-project'"
            )

        self.project_id = project_id or connection_params.get("project_id")
        self.dataset_id = dataset_id or connection_params.get("dataset_id", "")

        super().__init__(
            backend="bigquery",
            connection_params=connection_params,
            keep_connection_open=keep_connection_open,
        )

    def _create_hash_functions(self) -> dict:
        import ibis

        @ibis.udf.scalar.builtin
        def MD5(x: str) -> str:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
            ...

        @ibis.udf.scalar.builtin
        def FARM_FINGERPRINT(x: str) -> str:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
            ...

        @ibis.udf.scalar.builtin
        def SHA256(x: str) -> str:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
            ...

        @ibis.udf.scalar.builtin
        def TO_HEX(x: str) -> str:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
            ...

        @ibis.udf.scalar.builtin
        def LOWER(x: str) -> str:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
            ...

        def md5_hash(col_expr):  # noqa: ANN001, ANN202
            return LOWER(TO_HEX(MD5(col_expr.cast(str))))

        def farmhash_hash(col_expr):  # noqa: ANN001, ANN202
            return FARM_FINGERPRINT(col_expr).cast(str)

        def sha256_hash(col_expr):  # noqa: ANN001, ANN202
            return LOWER(TO_HEX(SHA256(col_expr)))

        return {
            HashAlgorithm.MD5: md5_hash,
            HashAlgorithm.FARMHASH: farmhash_hash,
            HashAlgorithm.SHA256: sha256_hash,
        }

    def _create_default_connectors(self) -> list[ReadOnlyConnector[BigQueryBackend, Any, Any]]:
        from metaxy.ext.bigquery.connectors.native import BigQueryTableConnector

        return [BigQueryTableConnector()]

    def get_default_hash_algorithm(self) -> HashAlgorithm:
        return HashAlgorithm.MD5

    def display(self) -> str:
        dataset_info = f"/{self.dataset_id}" if self.dataset_id else ""
        return f"BigQueryEngine(project={self.project_id}{dataset_info})"


def _build_bigquery_connection_params(
    *,
    project_id: str | None = None,
    dataset_id: str | None = None,
    credentials_path: str | None = None,
    credentials: Any | None = None,
    location: str | None = None,
) -> dict[str, Any]:
    """Build connection parameters for the Ibis BigQuery backend."""
    connection_params: dict[str, Any] = {}

    if project_id is not None:
        connection_params["project_id"] = project_id
    if dataset_id is not None:
        connection_params["dataset_id"] = dataset_id
    if location is not None:
        connection_params["location"] = location

    if credentials_path is not None:
        try:
            from google.oauth2 import service_account
        except ImportError as e:
            raise ImportError(
                "Google Cloud authentication libraries required for service account credentials. "
                "Install with: pip install google-auth"
            ) from e

        try:
            connection_params["credentials"] = service_account.Credentials.from_service_account_file(
                credentials_path,
                scopes=["https://www.googleapis.com/auth/bigquery"],
            )
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Service account credentials file not found: {credentials_path}") from e
        except Exception as e:
            raise ValueError(
                f"Invalid service account credentials file: {credentials_path}. "
                "Ensure it's a valid service account JSON key file."
            ) from e
    elif credentials is not None:
        connection_params["credentials"] = credentials

    return connection_params
