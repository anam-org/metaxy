"""Read filters on partition columns that query engines push into the table scans.

Each case names the fixture pair it reads (`partitioned` or `transform_partitioned`), its filters, and the number
of rows it returns.
"""

from datetime import datetime

import narwhals as nw

PARTITION_FILTER_CASES: dict[str, tuple[str, list[nw.Expr], int]] = {
    "equality": ("partitioned", [nw.col("dataset") == "needle"], 1),
    "and with an id column": ("partitioned", [(nw.col("dataset") == "needle") & (nw.col("chunk_id") == "c1")], 1),
    "or": ("partitioned", [(nw.col("dataset") == "needle") | (nw.col("dataset") == "missing")], 1),
    "date upper bound": ("transform_partitioned", [nw.col("recorded_at") <= datetime(2026, 11, 29, 23)], 1),
    "date range": (
        "transform_partitioned",
        [nw.col("recorded_at") >= datetime(2026, 11, 30), nw.col("recorded_at") < datetime(2026, 12, 1)],
        1,
    ),
    "and of two partitions": (
        "transform_partitioned",
        [(nw.col("dataset") == "needle") & (nw.col("recorded_at") <= datetime(2026, 11, 29, 23))],
        1,
    ),
}
