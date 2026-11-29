"""Table identifier types for metadata store backends.

Each storage backend has its own way of identifying tables. These frozen
dataclasses provide a type-safe, backend-specific table reference that
TableAdapter methods operate on.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from metaxy._decorators import public


@public
class TableRef(ABC):
    """Base class for table identifiers."""

    @abstractmethod
    def table_parts(self) -> tuple[str, ...]:
        """Return a tuple of table parts."""


@public
@public
@dataclass(frozen=True, slots=True)
class SQLTableIdentifier(TableRef):
    """Identifies a table in a SQL database.

    `database` is the dotted `catalog.schema` path that holds the table. If not set, the connection's default is used.
    """

    table_name: str
    database: str | None = None

    def table_parts(self) -> tuple[str, ...]:
        return (*(self.database.split(".") if self.database else ()), self.table_name)


@dataclass(frozen=True, slots=True)
class DeltaTableIdentifier(TableRef):
    """Identifies a Delta Lake table by its URI."""

    uri: str | Path
    storage_options: dict[str, Any] = field(default_factory=dict, hash=False)
    write_options: dict[str, Any] = field(default_factory=dict, hash=False)

    def table_parts(self) -> tuple[str, ...]:
        return (str(self.uri),)


@dataclass(frozen=True, slots=True)
class LanceTableIdentifier(TableRef):
    """Identifies a Lance table by its URI and by its name in the Lance database at `database`."""

    uri: str
    table_name: str
    database: str = ""
    connect_kwargs: dict[str, Any] = field(default_factory=dict, hash=False)

    def table_parts(self) -> tuple[str, ...]:
        return (self.uri,)
