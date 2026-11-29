"""Passive descriptor for where and in which format metadata is stored.

`StorageConfig` is a frozen Pydantic model that answers "where is the data?"
without any behaviour. Each subclass implements ``resolve()`` to translate a
``FeatureKey`` into a backend-specific ``TableRef``.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from metaxy._decorators import public

if TYPE_CHECKING:
    from metaxy.metadata_store.table_ref import TableRef
    from metaxy.models.types import FeatureKey


@public
class StorageConfig(BaseModel):
    """Base storage configuration.

    Subclasses add typed fields that describe the location and format of the data, and implement
    [`resolve`][metaxy.metadata_store.storage_config.StorageConfig.resolve].
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    @abstractmethod
    def resolve(self, key: FeatureKey) -> TableRef:
        """Translate a feature key into the table reference that IO handlers operate on."""

    def display(self) -> str:
        """Human-readable description of the storage location. It must not contain credentials."""
        return type(self).__name__
