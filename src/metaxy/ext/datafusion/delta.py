"""Delta Lake storage for the DataFusion compute engine."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import narwhals as nw
from packaging.version import Version

from metaxy.ext.polars.handlers.delta import _DeltaHandler

if TYPE_CHECKING:
    from ibis.backends.datafusion import Backend as DataFusionBackend

    from metaxy.ext.polars.handlers.delta import DeltaTableIdentifier
    from metaxy.metadata_store.storage_config import StorageConfig
    from metaxy.metadata_store.types import AccessMode


class DataFusionDeltaHandler(_DeltaHandler["DataFusionBackend"]):
    """Scan Delta snapshots in DataFusion and commit mutations through delta-rs."""

    def __init__(self) -> None:
        self._scans: dict[int, set[str]] = {}

    def on_open(self, conn: DataFusionBackend, mode: AccessMode, storage_config: StorageConfig) -> None:  # noqa: ARG002
        from deltalake import __version__

        if Version(__version__) < Version("1.7.0") or Version(conn.version) < Version("55.0.0"):
            raise ImportError("Delta Lake storage for DataFusion requires metaxy[datafusion-delta].")

    def read(
        self,
        conn: DataFusionBackend,
        table_id: DeltaTableIdentifier,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        from deltalake.exceptions import TableNotFoundError
        from ibis.util import gen_name

        try:
            snapshot = self._open_table(table_id)
        except TableNotFoundError:
            return None

        # A distinct registration keeps existing lazy reads bound to their snapshot after a write or delete.
        name = gen_name("metaxy_delta")
        conn.con.register_table(name, snapshot)
        self._scans.setdefault(id(conn), set()).add(name)
        frame = nw.from_native(conn.table(name), eager_only=False)
        assert isinstance(frame, nw.LazyFrame)
        if filters:
            frame = frame.filter(*filters)
        return frame if columns is None else frame.select(columns)

    def on_close(self, conn: DataFusionBackend, storage_config: StorageConfig) -> None:  # noqa: ARG002
        for name in self._scans.pop(id(conn), ()):
            conn.con.deregister_table(name)
