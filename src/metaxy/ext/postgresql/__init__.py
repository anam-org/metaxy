"""PostgreSQL metadata store extension."""

from metaxy.ext.postgresql.engine import PostgreSQLEngine
from metaxy.ext.postgresql.handlers.native import PostgreSQLTableHandler

__all__ = ["PostgreSQLEngine", "PostgreSQLTableHandler"]
