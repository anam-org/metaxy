"""Helpers for asset events fetched from a Dagster instance."""

from collections.abc import Mapping

import dagster as dg


def event_metadata(record: dg.EventLogRecord) -> Mapping[str, dg.MetadataValue]:
    """The metadata of an asset materialization or observation record."""
    event = record.asset_materialization or record.asset_observation
    assert event is not None, f"Record {record.storage_id} is not an asset materialization or observation."
    return event.metadata
