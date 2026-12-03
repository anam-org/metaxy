import importlib
import warnings
from typing import Any, Literal

import tomli_w
from pydantic import BaseModel, ConfigDict, field_validator, model_validator
from pydantic import Field as PydanticField

from metaxy._decorators import public
from metaxy._hashing import HashAlgorithm


@public
class ComponentConfig(BaseModel):
    """A store component (a compute engine, a storage or an IO handler) given by its import path and constructor arguments.

    The component class is imported when the component is built.

    Example:
        ```toml title="metaxy.toml"
        [stores.dev.engine]
        type = "metaxy.ext.duckdb.engine.DuckDBEngine"
        database = "metadata.db"
        ```
    """

    model_config = ConfigDict(extra="allow", frozen=True)

    type: str = PydanticField(description="Full import path to the component class.")

    @field_validator("type", mode="before")
    @classmethod
    def _class_to_import_path(cls, value: Any) -> Any:
        if isinstance(value, type):
            return f"{value.__module__}.{value.__qualname__}"
        return value

    def build(self, **kwargs: Any) -> Any:
        """Construct the component. `kwargs` are passed to the constructor along with the configured arguments."""
        module_path, _, class_name = self.type.rpartition(".")
        component_cls = getattr(importlib.import_module(module_path), class_name)
        return component_cls(**(self.model_extra or {}), **kwargs)


@public
class StoreConfig(BaseModel):
    """Configuration of a [`MetadataStore`][metaxy.MetadataStore]: a compute engine, its storages and fallback stores.

    Example:
        ```toml title="metaxy.toml"
        [stores.dev]
        fallback_stores = ["prod"]

        [stores.dev.engine]
        type = "metaxy.ext.polars.engine.PolarsEngine"

        [stores.dev.storage]
        type = "metaxy.ext.delta.DeltaStorageConfig"
        location = "s3://my-bucket/dev"

        [[stores.dev.fallback_storage]]
        type = "metaxy.ext.delta.DeltaStorageConfig"
        location = "s3://my-bucket/prod"
        ```

    Example: Custom IO handler
        ```toml title="metaxy.toml"
        [[stores.dev.handlers]]
        type = "my_project.storage.MyFormatHandler"
        ```
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    @model_validator(mode="before")
    @classmethod
    def _warn_about_unknown_settings(cls, data: Any) -> Any:
        """Warn about settings that are not store fields. They are ignored, so stale environment variables do not
        stop the configuration from loading."""
        if isinstance(data, dict) and (unknown := sorted(data.keys() - cls.model_fields.keys())):
            warnings.warn(
                f"Ignoring unknown store settings: {', '.join(unknown)}. "
                f"This is typically caused by environment variables.",
                UserWarning,
                stacklevel=2,
            )
        return data

    engine: ComponentConfig = PydanticField(description="Compute engine that runs versioning and performs I/O.")
    handlers: list[ComponentConfig] = PydanticField(
        default_factory=list,
        description="Extra IO handlers for the engine. They are tried before the engine's default handlers.",
    )
    storage: ComponentConfig | None = PydanticField(
        default=None,
        description="Primary storage. If not set, the engine's native storage is used.",
    )
    fallback_storage: list[ComponentConfig] = PydanticField(
        default_factory=list,
        description="Read-only storages, read through the same engine after the primary storage.",
    )
    fallback_stores: list[str] = PydanticField(
        default_factory=list,
        description="List of fallback store names to search when features are not found in the current store.",
    )
    hash_algorithm: HashAlgorithm | None = PydanticField(
        default=None,
        description="Hash algorithm for versioning. If None, uses store's default.",
    )
    versioning_engine: Literal["auto", "native", "polars"] = PydanticField(
        default="auto",
        description="Which versioning engine to use: 'auto' (prefer native), 'native', or 'polars'.",
    )
    auto_create_tables: bool | None = PydanticField(
        default=None,
        description="Whether to create tables automatically when writing new features.",
    )

    def to_toml(self) -> str:
        """Serialize to TOML string.

        Returns:
            TOML representation of this store configuration.
        """
        return tomli_w.dumps(self.model_dump(mode="json", exclude_none=True))
