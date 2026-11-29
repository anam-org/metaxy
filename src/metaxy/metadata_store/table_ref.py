"""Table identifier types for metadata store backends.

Each storage backend has its own way of identifying tables. Storages resolve feature keys into these
frozen table references, and IO handlers operate on them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from metaxy._decorators import public


@public
class TableRef(ABC):
    """Base class for table identifiers."""

    @abstractmethod
    def table_parts(self) -> tuple[str, ...]:
        """Return a tuple of table parts."""


@public
@dataclass(frozen=True, slots=True)
class SQLTableIdentifier(TableRef):
    """Identifies a table in a SQL database.

    `database` is the dotted `catalog.schema` path that holds the table. If not set, the connection's default is used.
    """

    table_name: str
    database: str | None = None

    @property
    def qualified_name(self) -> str:
        """The dotted name of the table, qualified with `database` if it is set."""
        return ".".join(self.table_parts())

    def table_parts(self) -> tuple[str, ...]:
        return (*(self.database.split(".") if self.database else ()), self.table_name)
