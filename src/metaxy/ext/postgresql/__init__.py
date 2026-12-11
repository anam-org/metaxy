"""PostgreSQL metadata store extension."""

from metaxy.ext.postgresql.connectors.native import PostgreSQLTableConnector
from metaxy.ext.postgresql.engine import PostgreSQLEngine

__all__ = ["PostgreSQLEngine", "PostgreSQLTableConnector"]
