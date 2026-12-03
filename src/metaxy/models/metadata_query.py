"""Parsing for metadata query strings."""

from __future__ import annotations

import re
from functools import cached_property
from typing import Self
from urllib.parse import unquote

import narwhals as nw
from pydantic import Field, model_validator

from metaxy._decorators import public
from metaxy.models.bases import _FrozenBaseModel
from metaxy.models.filter_expression import parse_filter_string
from metaxy.models.types import FeatureKey

_METADATA_QUERY_PATTERN = re.compile(
    r"(?P<key>[^:?\s]+)(?::(?P<version>[^:?\s]+))?(?:\?(?P<filters>(?!\s)[^?\r\n]+(?<!\s)))?"
)
_INVALID_PERCENT_ESCAPE = re.compile(r"%(?![0-9A-Fa-f]{2})")


@public
class MetadataQueryParseError(ValueError):
    """Raised when a metadata query string is invalid."""


@public
class MetadataQuery(_FrozenBaseModel):
    """A parsed ``<key>:<version>?<filters>`` metadata query."""

    key: FeatureKey
    version: str = Field(default="current", pattern=r"^[A-Za-z0-9]+$")
    filters: tuple[str, ...] = ()

    @classmethod
    def from_string(cls, query: str) -> Self:
        """Parse ``<key>[:<version>][?<filter>[&<filter>...]]``."""
        match = _METADATA_QUERY_PATTERN.fullmatch(query)
        if match is None:
            raise MetadataQueryParseError(f"Invalid metadata query: {query!r}")

        try:
            return cls(
                key=FeatureKey(match["key"]),
                version=match["version"] or "current",
                filters=_decode_filters(match["filters"]),
            )
        except ValueError as exc:
            raise MetadataQueryParseError(f"Invalid metadata query {query!r}: {exc}") from exc

    @model_validator(mode="after")
    def _parse_filters(self) -> Self:
        _ = self.filter_expressions
        return self

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MetadataQuery):
            return NotImplemented
        return (self.key, self.version, self.filters) == (other.key, other.version, other.filters)

    def __hash__(self) -> int:
        return hash((self.key, self.version, self.filters))

    @cached_property
    def filter_expressions(self) -> tuple[nw.Expr, ...]:
        """Return filters as Narwhals expressions."""
        return tuple(parse_filter_string(filter_) for filter_ in self.filters)


def _decode_filters(filters: str | None) -> tuple[str, ...]:
    """Split filters on ``&`` and percent-decode each one."""
    if filters is None:
        return ()
    if _INVALID_PERCENT_ESCAPE.search(filters):
        raise ValueError("Invalid percent escape.")
    return tuple(unquote(item, errors="strict") for item in filters.split("&"))


__all__ = [
    "MetadataQuery",
    "MetadataQueryParseError",
]
