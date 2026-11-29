"""BigQuery metadata store — thin wrapper that composes BigQueryEngine + IbisStorageConfig."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from metaxy._decorators import public
from metaxy.ext.ibis.engine import IbisStorageConfig
from metaxy.ext.ibis.metadata_store import IbisMetadataStoreConfig
from metaxy.metadata_store.base import MetadataStore


@public
class BigQueryMetadataStoreConfig(IbisMetadataStoreConfig):
    """Configuration for BigQueryMetadataStore.

    Example:
        ```toml title="metaxy.toml"
        [stores.dev]
        type = "metaxy.ext.bigquery.BigQueryMetadataStore"

        [stores.dev.config]
        project_id = "my-project"
        dataset_id = "my_dataset"
        credentials_path = "/path/to/service-account.json"
        ```
    """

    project_id: str | None = Field(default=None, description="Google Cloud project ID containing the dataset.")
    dataset_id: str | None = Field(default=None, description="BigQuery dataset name for storing metadata tables.")
    credentials_path: str | None = Field(default=None, description="Path to service account JSON file.")
    credentials: Any | None = Field(default=None, description="Google Cloud credentials object.")
    location: str | None = Field(
        default=None,
        description="Default location for BigQuery resources (e.g., 'US', 'EU').",
    )


@public
class BigQueryMetadataStore(MetadataStore):
    """[BigQuery](https://cloud.google.com/bigquery) metadata store using [Ibis](https://ibis-project.org/) backend.

    Example: Basic Connection
        <!-- skip next -->
        ```py
        store = BigQueryMetadataStore(
            project_id="my-project",
            dataset_id="my_dataset",
        )
        ```

    Example: With Service Account
        <!-- skip next -->
        ```py
        store = BigQueryMetadataStore(
            project_id="my-project",
            dataset_id="my_dataset",
            credentials_path="/path/to/service-account.json",
        )
        ```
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
        fallback_stores: list[MetadataStore] | None = None,
        table_prefix: str | None = None,
        **kwargs: Any,
    ) -> None:
        from metaxy.ext.bigquery.engine import BigQueryEngine

        super().__init__(
            engine=BigQueryEngine(
                project_id=project_id,
                dataset_id=dataset_id,
                credentials_path=credentials_path,
                credentials=credentials,
                location=location,
                connection_params=connection_params,
            ),
            storage=IbisStorageConfig(location=project_id or "bigquery", table_prefix=table_prefix or ""),
            fallback_stores=fallback_stores,
            **kwargs,
        )

    @classmethod
    def config_model(cls) -> type[BigQueryMetadataStoreConfig]:
        return BigQueryMetadataStoreConfig
