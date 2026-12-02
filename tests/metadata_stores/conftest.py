"""Common fixtures for metadata store core tests."""

from collections.abc import Generator
from pathlib import Path

import pytest
from metaxy import HashAlgorithm
from metaxy.config import MetaxyConfig
from metaxy.ext.duckdb import DuckDBEngine
from metaxy.metadata_store import MetadataStore
from pytest_cases import fixture, parametrize_with_cases

from metaxy_testing import HashAlgorithmCases


class BasicStoreCases:
    """Minimal store cases for backend-agnostic API tests."""

    def case_duckdb(self, tmp_path: Path) -> MetadataStore:
        return MetadataStore(engine=DuckDBEngine(tmp_path / "test.duckdb"))


@fixture
@parametrize_with_cases("store", cases=BasicStoreCases)
def persistent_store(store: MetadataStore) -> MetadataStore:
    """Parametrized persistent store."""
    return store


@pytest.fixture
def ibis_store(tmp_path: Path) -> MetadataStore:
    """Ibis store (DuckDB, xxhash64)."""
    return MetadataStore(engine=DuckDBEngine(tmp_path / "test.duckdb"), hash_algorithm=HashAlgorithm.XXHASH64)


@pytest.fixture
def default_hash_algorithm() -> HashAlgorithm:
    """Single default hash algorithm for non-hash tests (xxhash64).

    Use this fixture when you need a hash algorithm but aren't testing
    hash algorithm behavior specifically.
    """
    return HashAlgorithm.XXHASH64


@fixture
@parametrize_with_cases("algo", cases=HashAlgorithmCases)
def hash_algorithm(algo: HashAlgorithm) -> HashAlgorithm:
    """Parametrized hash algorithm fixture for hash algorithm tests.

    This creates the Cartesian product with store fixtures that use it.
    """
    return algo


@pytest.fixture
def config_with_truncation(truncation_length: int | None) -> Generator[MetaxyConfig, None, None]:
    """Fixture that sets MetaxyConfig with hash_truncation_length.

    The test must be parametrized on truncation_length for this fixture to work.

    Usage:
        @pytest.mark.parametrize("truncation_length", [None, 8, 16, 32])
        def test_something(config_with_truncation):
            # Config is already set with the truncation length from the parameter
            pass
    """
    config = MetaxyConfig.get().model_copy(update={"hash_truncation_length": truncation_length})

    with config.use():
        yield config
