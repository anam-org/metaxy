"""PostgreSQL metadata store extension."""

from metaxy.ext.postgresql.engine import PostgreSQLEngine
from metaxy.ext.postgresql.handlers.native import PostgreSQLSQLHandler

__all__ = ["PostgreSQLEngine", "PostgreSQLSQLHandler"]
