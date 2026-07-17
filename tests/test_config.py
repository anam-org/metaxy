"""Tests for configuration system."""

import warnings
from pathlib import Path

import pytest
from metaxy.config import (
    InvalidConfigError,
    MetaxyConfig,
    StoreConfig,
)
from metaxy.config.utils import _collect_dict_keys
from metaxy.ext.delta import DeltaStorage
from metaxy.ext.duckdb.engine import DuckDBEngine
from metaxy.ext.ibis import IbisStorage
from metaxy.ext.polars.engine import PolarsEngine
from metaxy.metadata_store import MetadataStore


class TestCollectDictKeys:
    """Tests for _collect_dict_keys helper function."""

    def test_empty_dict(self) -> None:
        assert _collect_dict_keys({}) == []

    def test_flat_dict(self) -> None:
        result = _collect_dict_keys({"a": 1, "b": 2})
        assert set(result) == {"a", "b"}

    def test_nested_dict(self) -> None:
        result = _collect_dict_keys({"config": {"host": "localhost", "port": 5432}})
        assert set(result) == {"config", "config.host", "config.port"}

    def test_deeply_nested_dict(self) -> None:
        result = _collect_dict_keys({"a": {"b": {"c": {"d": 1}}}})
        assert set(result) == {"a", "a.b", "a.b.c", "a.b.c.d"}

    def test_dict_with_list_value(self) -> None:
        """Lists should not be recursed into."""
        result = _collect_dict_keys({"items": [1, 2, 3], "name": "test"})
        assert set(result) == {"items", "name"}

    def test_dict_with_none_value(self) -> None:
        result = _collect_dict_keys({"value": None, "other": "test"})
        assert set(result) == {"value", "other"}

    def test_dict_with_mixed_values(self) -> None:
        result = _collect_dict_keys(
            {
                "string": "hello",
                "number": 42,
                "nested": {"inner": "value"},
                "list": [1, 2],
                "none": None,
            }
        )
        assert set(result) == {
            "string",
            "number",
            "nested",
            "nested.inner",
            "list",
            "none",
        }


def test_store_config_basic(tmp_path: Path) -> None:
    config = StoreConfig(
        engine={"type": PolarsEngine},
        storage={"type": DeltaStorage, "location": str(tmp_path / "delta_store")},
    )

    assert config.engine.type == "metaxy.ext.polars.engine.PolarsEngine"
    assert config.storage is not None
    assert config.storage.type == "metaxy.ext.delta.DeltaStorage"
    assert config.storage.model_extra == {"location": str(tmp_path / "delta_store")}


def test_store_config_with_options(tmp_path: Path) -> None:
    config = StoreConfig(
        engine={"type": PolarsEngine},
        storage={"type": DeltaStorage, "location": str(tmp_path / "delta_store")},
        fallback_stores=["prod"],
    )

    assert config.fallback_stores == ["prod"]


def test_store_config_without_engine_is_rejected() -> None:
    with pytest.warns(UserWarning, match="Ignoring unknown store settings: config, type"):
        with pytest.raises(ValueError, match="engine\n  Field required"):
            StoreConfig.model_validate({"type": "metaxy.MetadataStore", "config": {"root_path": "/tmp"}})


def test_store_config_ignores_unknown_keys_with_warning() -> None:
    with pytest.warns(UserWarning, match=r"Ignoring unknown store settings: config\."):
        config = StoreConfig.model_validate(
            {"engine": {"type": "metaxy.ext.polars.engine.PolarsEngine"}, "config": {"root_path": "/tmp"}}
        )

    assert config.engine.type == "metaxy.ext.polars.engine.PolarsEngine"


def test_component_config_requires_type() -> None:
    with pytest.raises(ValueError, match="engine.type"):
        StoreConfig.model_validate({"engine": {"database": ":memory:"}})


def test_store_config_from_dict_builds_store(tmp_path: Path) -> None:
    store = MetadataStore.from_config(
        StoreConfig(
            engine={"type": "metaxy.ext.duckdb.engine.DuckDBEngine", "database": str(tmp_path / "m.duckdb")},
            storage={"type": "metaxy.ext.ibis.IbisStorage", "database": "dev"},
        )
    )

    assert isinstance(store.engine, DuckDBEngine)
    assert store.storage == IbisStorage(database="dev")


def test_metaxy_config_default() -> None:
    config = MetaxyConfig()

    assert config.store == "dev"
    assert config.stores == {}
    assert (
        config.created_at_column,
        config.updated_at_column,
        config.deleted_at_column,
    ) == ("metaxy_created_at", "metaxy_updated_at", "metaxy_deleted_at")


def test_lifecycle_columns_must_be_distinct() -> None:
    with pytest.raises(ValueError, match="must be distinct"):
        MetaxyConfig(created_at_column="timestamp", updated_at_column="timestamp")


@pytest.mark.parametrize("name", ["metaxy_feature_version", "__stale_by_predicate", "__sample_concat"])
def test_lifecycle_columns_cannot_use_reserved_names(name: str) -> None:
    with pytest.raises(ValueError, match="conflict with reserved"):
        MetaxyConfig(created_at_column=name)


def test_bare_construction_does_not_auto_discover_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """MetaxyConfig() should not pick up a metaxy.toml from cwd."""
    (tmp_path / "metaxy.toml").write_text('project = "should-not-load"\nstore = "sneaky"\n')
    monkeypatch.chdir(tmp_path)

    config = MetaxyConfig()

    assert config.project is None
    assert config.store == "dev"


def test_metaxy_config_from_dict(tmp_path: Path) -> None:
    config = MetaxyConfig(
        store="staging",
        stores={
            "dev": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_dev")},
            ),
            "staging": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_staging")},
                fallback_stores=["prod"],
            ),
            "prod": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_prod")},
            ),
        },
    )

    assert config.store == "staging"
    assert len(config.stores) == 3
    assert "dev" in config.stores
    assert "staging" in config.stores
    assert "prod" in config.stores


def test_load_from_metaxy_toml(tmp_path: Path) -> None:
    # Use as_posix() to ensure forward slashes on Windows (TOML-safe)
    dev_path = (tmp_path / "delta_dev").as_posix()
    prod_path = (tmp_path / "delta_prod").as_posix()

    # Create metaxy.toml
    config_file = tmp_path / "metaxy.toml"
    config_file.write_text(f"""
store = "dev"

[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.dev.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{dev_path}"

[stores.prod]
fallback_stores = []

[stores.prod.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.prod.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{prod_path}"
""")

    # Load config
    config = MetaxyConfig.load(config_file)

    assert config.store == "dev"
    assert len(config.stores) == 2
    assert config.stores["dev"].engine.type == "metaxy.ext.polars.engine.PolarsEngine"
    assert config.stores["prod"].fallback_stores == []


def test_load_from_pyproject_toml(tmp_path: Path) -> None:
    # Use as_posix() to ensure forward slashes on Windows (TOML-safe)
    staging_path = (tmp_path / "delta_staging").as_posix()
    prod_path = (tmp_path / "delta_prod").as_posix()

    config_file = tmp_path / "pyproject.toml"
    config_file.write_text(f"""
[project]
name = "test"

[tool.metaxy]
store = "staging"

[tool.metaxy.stores.staging]
fallback_stores = ["prod"]

[tool.metaxy.stores.staging.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[tool.metaxy.stores.staging.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{staging_path}"

[tool.metaxy.stores.prod.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[tool.metaxy.stores.prod.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{prod_path}"
""")

    config = MetaxyConfig.load(config_file)

    assert config.store == "staging"
    assert len(config.stores) == 2
    assert config.stores["staging"].fallback_stores == ["prod"]


def test_load_from_metaxy_config_env_var(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that METAXY_CONFIG env var is respected for config file location."""
    # Use as_posix() to ensure forward slashes on Windows (TOML-safe)
    custom_path = (tmp_path / "delta_custom").as_posix()

    # Create config file in a non-standard location
    config_dir = tmp_path / "custom" / "config" / "location"
    config_dir.mkdir(parents=True)
    config_file = config_dir / "my-metaxy-config.toml"
    config_file.write_text(f"""
project = "env_var_project"
store = "custom"

[stores.custom.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.custom.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{custom_path}"
""")

    # Set the env var to point to our config file
    monkeypatch.setenv("METAXY_CONFIG", str(config_file))

    # Load config without specifying file - should use env var
    config = MetaxyConfig.load()

    assert config.project == "env_var_project"
    assert config.store == "custom"
    assert config.stores["custom"].engine.type == "metaxy.ext.polars.engine.PolarsEngine"
    assert config.config_file == config_file.resolve()


def test_init_respects_metaxy_config_env_var(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that init respects METAXY_CONFIG env var."""
    from metaxy import init

    # Use as_posix() to ensure forward slashes on Windows (TOML-safe)
    dev_path = (tmp_path / "delta_dev").as_posix()

    # Create config file with entrypoints
    config_file = tmp_path / "metaxy.toml"
    config_file.write_text(f"""
project = "init_test_project"
store = "dev"

[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.dev.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{dev_path}"
""")

    # Set the env var
    monkeypatch.setenv("METAXY_CONFIG", str(config_file))

    # Call init without specifying config file
    config = init()

    assert config.project == "init_test_project"
    assert config.config_file == config_file.resolve()


def test_init_with_prebuilt_config(tmp_path: Path) -> None:
    """Test that init accepts a pre-built MetaxyConfig."""
    from metaxy import init

    # Create a pre-built config
    prebuilt_config = MetaxyConfig(
        project="prebuilt_project",
        store="dev",
        stores={
            "dev": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_dev")},
            )
        },
    )

    # Call init with the pre-built config
    result = init(prebuilt_config)

    # Should return the same config object
    assert result is prebuilt_config
    assert result.project == "prebuilt_project"


def test_get_store_instantiates_correctly(tmp_path: Path) -> None:
    config = MetaxyConfig(
        store="dev",
        stores={
            "dev": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_dev")},
            )
        },
    )

    store = config.get_store("dev")

    assert isinstance(store.storage, DeltaStorage)
    assert store.fallback_stores == []


def test_get_store_with_fallback_chain(tmp_path: Path) -> None:
    config = MetaxyConfig(
        stores={
            "dev": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_dev")},
                fallback_stores=["staging"],
            ),
            "staging": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_staging")},
                fallback_stores=["prod"],
            ),
            "prod": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_prod")},
            ),
        },
    )

    dev_store = config.get_store("dev")

    assert isinstance(dev_store.storage, DeltaStorage)
    assert len(dev_store.fallback_stores) == 1

    staging_store = dev_store.fallback_stores[0]
    assert isinstance(staging_store.storage, DeltaStorage)
    assert len(staging_store.fallback_stores) == 1

    prod_store = staging_store.fallback_stores[0]
    assert isinstance(prod_store.storage, DeltaStorage)
    assert len(prod_store.fallback_stores) == 0


def test_get_store_uses_default(tmp_path: Path) -> None:
    config = MetaxyConfig(
        store="staging",
        stores={
            "dev": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_dev")},
            ),
            "staging": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_staging")},
            ),
        },
    )

    # Without name, should use store
    store = config.get_store()
    assert isinstance(store.storage, DeltaStorage)

    # Verify it's actually staging by checking it has no special config
    # (would need better verification in real scenario)


def test_get_store_nonexistent_raises(tmp_path: Path) -> None:
    config = MetaxyConfig(
        stores={
            "dev": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_dev")},
            )
        }
    )

    with pytest.raises(InvalidConfigError, match="Store 'nonexistent' not found"):
        config.get_store("nonexistent")


def test_config_with_env_vars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Use as_posix() to ensure forward slashes on Windows (TOML-safe)
    dev_path = (tmp_path / "delta_dev").as_posix()
    prod_path = tmp_path / "delta_prod"

    # Create config file
    config_file = tmp_path / "metaxy.toml"
    config_file.write_text(f"""
store = "dev"

[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.dev.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{dev_path}"
""")

    # Override store via env var
    monkeypatch.setenv("METAXY_STORE", "prod")

    # Also add prod store via env var (pydantic-settings supports this!)
    monkeypatch.setenv("METAXY_STORES__PROD__ENGINE__TYPE", "metaxy.ext.polars.engine.PolarsEngine")
    monkeypatch.setenv("METAXY_STORES__PROD__STORAGE__TYPE", "metaxy.ext.delta.DeltaStorage")
    monkeypatch.setenv("METAXY_STORES__PROD__STORAGE__LOCATION", str(prod_path))

    config = MetaxyConfig.load(config_file)

    # Env var should override TOML
    assert config.store == "prod"

    # Store from env var should be available
    assert "prod" in config.stores
    assert config.get_store("prod").storage == DeltaStorage(location=str(prod_path))


@pytest.fixture
def delta_config_file(tmp_path: Path) -> Path:
    config_file = tmp_path / "metaxy.toml"
    config_file.write_text(f"""
[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.dev.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{(tmp_path / "delta_dev").as_posix()}"
""")
    return config_file


@pytest.mark.parametrize(
    ("env_value", "expected"),
    [
        ("[]", []),
        ('["prod"]', ["prod"]),
    ],
)
def test_store_config_env_var_fallback_stores_json_decoding(
    delta_config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    env_value: str,
    expected: list[str],
) -> None:
    monkeypatch.setenv("METAXY_STORES__DEV__FALLBACK_STORES", env_value)

    config = MetaxyConfig.load(delta_config_file)

    assert config.stores["dev"].fallback_stores == expected


@pytest.mark.parametrize(
    ("env_key", "env_value", "expected"),
    [
        ("STORAGE_OPTIONS", '{"key": "value"}', {"key": "value"}),
        ("LOCATION", "[not json", "[not json"),
    ],
)
def test_component_config_env_var_json_decoding(
    delta_config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    env_key: str,
    env_value: str,
    expected: object,
) -> None:
    """JSON arrays and objects in component arguments set with env vars are decoded, other values stay strings."""
    monkeypatch.setenv(f"METAXY_STORES__DEV__STORAGE__{env_key}", env_value)

    config = MetaxyConfig.load(delta_config_file)

    storage = config.stores["dev"].storage
    assert storage is not None
    assert storage.model_extra is not None
    assert storage.model_extra[env_key.lower()] == expected


def test_store_config_env_var_json_list_creates_store(delta_config_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("METAXY_STORES__DEV__FALLBACK_STORES", "[]")
    monkeypatch.setenv("METAXY_STORES__DEV__STORAGE__STORAGE_OPTIONS", '{"key": "value"}')

    store = MetaxyConfig.load(delta_config_file).get_store("dev")

    assert isinstance(store.storage, DeltaStorage)
    assert store.storage.storage_options == {"key": "value"}
    assert store.fallback_stores == []


def test_component_config_accepts_non_json_python_values(tmp_path: Path) -> None:
    database = tmp_path / "metadata.duckdb"

    config = StoreConfig(engine={"type": DuckDBEngine, "database": database})

    assert config.engine.model_extra == {"database": database}


def test_partial_env_var_store_config_filtered_out_with_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that partial env vars for a store are filtered out with a warning.

    When env vars like METAXY_STORES__PROD__ENGINE__CONNECTION_STRING are set
    without METAXY_STORES__PROD__ENGINE__TYPE, the incomplete store config should be
    filtered out and a warning emitted that includes the fields that were set.
    """
    # Use as_posix() to ensure forward slashes on Windows (TOML-safe)
    dev_path = (tmp_path / "delta_dev").as_posix()

    # Create config file with only dev store
    config_file = tmp_path / "metaxy.toml"
    config_file.write_text(f"""
store = "dev"

[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.dev.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{dev_path}"
""")

    # Set partial config for prod store (engine arguments but no engine type)
    monkeypatch.setenv("METAXY_STORES__PROD__ENGINE__CONNECTION_STRING", "clickhouse://localhost")

    # Config should load successfully but emit a warning with field hints
    with pytest.warns(
        UserWarning,
        match=r"Ignoring incomplete store config 'prod'.*has fields: engine.*environment variables",
    ):
        config = MetaxyConfig.load(config_file)

    # dev store should work
    assert config.stores["dev"].engine.type == "metaxy.ext.polars.engine.PolarsEngine"

    # prod store should be filtered out (not present) since it lacks 'engine.type'
    assert "prod" not in config.stores


def test_incomplete_store_warning_shows_all_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the warning for incomplete stores lists all fields that were set."""
    # Use as_posix() to ensure forward slashes on Windows (TOML-safe)
    dev_path = (tmp_path / "delta_dev").as_posix()

    config_file = tmp_path / "metaxy.toml"
    config_file.write_text(f"""
store = "dev"

[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.dev.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{dev_path}"
""")

    # Set multiple fields for an incomplete store
    monkeypatch.setenv("METAXY_STORES__PROD__ENGINE__CONNECTION_STRING", "clickhouse://localhost")
    monkeypatch.setenv("METAXY_STORES__PROD__STORAGE__DATABASE", "prod")

    with pytest.warns(UserWarning) as record:
        MetaxyConfig.load(config_file)

    # Find the warning for 'prod' store
    prod_warnings = [w for w in record if "prod" in str(w.message)]
    assert len(prod_warnings) == 1

    warning_msg = str(prod_warnings[0].message)
    assert "missing required 'engine.type' field" in warning_msg
    assert "has fields:" in warning_msg
    # Should show nested fields with dot notation
    assert "engine.connection_string" in warning_msg
    assert "storage.database" in warning_msg
    assert "environment variables" in warning_msg


def test_unknown_store_settings_from_environment_are_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_file = tmp_path / "metaxy.toml"
    config_file.write_text("""
store = "prod"

[stores.prod.engine]
type = "metaxy.ext.clickhouse.engine.ClickHouseEngine"
""")
    monkeypatch.setenv("METAXY_STORES__PROD__ENGINE__CONNECTION_STRING", "clickhouse://localhost")
    monkeypatch.setenv("METAXY_STORES__PROD__CONFIG__CONNECTION_STRING", "clickhouse://localhost")

    with pytest.warns(UserWarning, match=r"Ignoring unknown store settings: config\..*environment variables"):
        config = MetaxyConfig.load(config_file)

    assert config.stores["prod"].engine.model_extra == {"connection_string": "clickhouse://localhost"}


def test_hash_algorithm_must_match_in_fallback_chain(tmp_path: Path) -> None:
    from metaxy.versioning.types import HashAlgorithm

    config = MetaxyConfig(
        stores={
            "dev": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_dev")},
                hash_algorithm="sha256",
                fallback_stores=["staging"],
            ),
            "staging": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_staging")},
                hash_algorithm="sha256",
                fallback_stores=["prod"],
            ),
            "prod": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_prod")},
                hash_algorithm="sha256",
            ),
        },
    )

    dev_store = config.get_store("dev")
    assert dev_store.hash_algorithm == HashAlgorithm.SHA256

    staging_store = dev_store.fallback_stores[0]
    assert staging_store.hash_algorithm == HashAlgorithm.SHA256

    prod_store = staging_store.fallback_stores[0]
    assert prod_store.hash_algorithm == HashAlgorithm.SHA256


def test_hash_algorithm_defaults_to_xxhash32(tmp_path: Path) -> None:
    from metaxy.versioning.types import HashAlgorithm

    config = MetaxyConfig(
        stores={
            "dev": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_dev")},
                fallback_stores=["prod"],
            ),
            "prod": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_prod")},
            ),
        },
    )

    dev_store = config.get_store("dev")
    assert dev_store.hash_algorithm == HashAlgorithm.XXHASH32

    prod_store = dev_store.fallback_stores[0]
    assert prod_store.hash_algorithm == HashAlgorithm.XXHASH32


def test_hash_algorithm_conflict_raises_error(tmp_path: Path) -> None:
    config = MetaxyConfig(
        stores={
            "dev": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_dev")},
                hash_algorithm="sha256",
                fallback_stores=["prod"],
            ),
            "prod": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_prod")},
                hash_algorithm="md5",
            ),
        },
    )

    dev_store = config.get_store("dev")
    with pytest.raises(
        ValueError,
        match="Fallback store 'prod' uses hash_algorithm='md5' but parent store uses 'sha256'",
    ):
        _ = dev_store.fallback_stores[0]


def test_store_respects_configured_hash_algorithm(tmp_path: Path) -> None:
    from metaxy.versioning.types import HashAlgorithm

    config = MetaxyConfig(
        stores={
            "dev": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_dev")},
                hash_algorithm="md5",
            ),
        },
    )

    store = config.get_store("dev")

    # Store should use the configured algorithm
    assert store.hash_algorithm == HashAlgorithm.MD5


def test_env_var_expansion_in_toml_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that ${VAR} syntax expands environment variables in TOML config."""
    # Set environment variables
    monkeypatch.setenv("DAGSTER_CLOUD_GIT_BRANCH", "feature-branch")
    monkeypatch.setenv("MY_PROJECT_NAME", "test-project")

    # Use as_posix() to ensure forward slashes on Windows (TOML-safe)
    dev_path = (tmp_path / "delta_dev").as_posix()

    config_file = tmp_path / "metaxy.toml"
    config_file.write_text(f"""
store = "dev"
project = "${{MY_PROJECT_NAME}}"

[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.dev.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{dev_path}"
branch = "${{DAGSTER_CLOUD_GIT_BRANCH}}"
""")

    config = MetaxyConfig.load(config_file)

    assert config.project == "test-project"
    storage = config.stores["dev"].storage
    assert storage is not None
    assert storage.model_extra is not None
    assert storage.model_extra["branch"] == "feature-branch"


def test_env_var_expansion_with_default_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that ${VAR:-default} syntax uses default when env var is not set."""
    # Ensure the variable is NOT set
    monkeypatch.delenv("UNSET_VAR", raising=False)
    # Set one variable to verify it takes precedence over default
    monkeypatch.setenv("SET_VAR", "actual-value")

    # Use as_posix() to ensure forward slashes on Windows (TOML-safe)
    dev_path = (tmp_path / "delta_dev").as_posix()

    config_file = tmp_path / "metaxy.toml"
    config_file.write_text(f"""
store = "dev"
project = "${{UNSET_VAR:-default-project}}"

[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.dev.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{dev_path}"
value_with_default = "${{SET_VAR:-fallback}}"
unset_with_default = "${{ANOTHER_UNSET:-my-default}}"
""")

    config = MetaxyConfig.load(config_file)

    assert config.project == "default-project"
    storage = config.stores["dev"].storage
    assert storage is not None
    assert storage.model_extra is not None
    assert storage.model_extra["value_with_default"] == "actual-value"
    assert storage.model_extra["unset_with_default"] == "my-default"


def test_env_var_expansion_in_nested_structures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that env vars are expanded in nested dicts and lists."""
    monkeypatch.setenv("STORE_PATH", "/data/metadata")
    monkeypatch.setenv("FALLBACK_STORE", "prod")

    # Use as_posix() to ensure forward slashes on Windows (TOML-safe)
    dev_path = (tmp_path / "delta_dev").as_posix()

    config_file = tmp_path / "metaxy.toml"
    config_file.write_text(f"""
store = "dev"
entrypoints = ["${{STORE_PATH}}/features", "another/path"]

[stores.dev]
fallback_stores = ["${{FALLBACK_STORE}}"]

[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.dev.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{dev_path}"
path = "${{STORE_PATH}}"
""")

    config = MetaxyConfig.load(config_file)

    assert config.entrypoints == ["/data/metadata/features", "another/path"]
    storage = config.stores["dev"].storage
    assert storage is not None
    assert storage.model_extra is not None
    assert storage.model_extra["path"] == "/data/metadata"
    assert config.stores["dev"].fallback_stores == ["prod"]


def test_get_store_with_fallback_chain_delta(tmp_path: Path) -> None:
    """Fallback stores are correctly attached for Delta stores via config."""
    config = MetaxyConfig(
        stores={
            "dev": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "dev")},
                fallback_stores=["staging"],
            ),
            "staging": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "staging")},
                fallback_stores=["prod"],
            ),
            "prod": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "prod")},
            ),
        },
    )

    dev_store = config.get_store("dev")
    assert isinstance(dev_store.storage, DeltaStorage)
    assert len(dev_store.fallback_stores) == 1

    staging_store = dev_store.fallback_stores[0]
    assert isinstance(staging_store.storage, DeltaStorage)
    assert len(staging_store.fallback_stores) == 1

    prod_store = staging_store.fallback_stores[0]
    assert isinstance(prod_store.storage, DeltaStorage)
    assert len(prod_store.fallback_stores) == 0


def test_get_store_with_fallback_chain_delta_from_toml(tmp_path: Path) -> None:
    """Fallback stores are correctly attached when loading Delta stores from TOML."""
    dev_path = (tmp_path / "dev").as_posix()
    branch_path = (tmp_path / "branch").as_posix()

    config_file = tmp_path / "metaxy.toml"
    config_file.write_text(f"""
project = "test-project"

[stores.dev]
fallback_stores = ["branch"]

[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.dev.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{dev_path}"

[stores.branch.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.branch.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{branch_path}"
""")

    config = MetaxyConfig.load(config_file)
    dev_store = config.get_store("dev")

    assert isinstance(dev_store.storage, DeltaStorage)
    assert len(dev_store.fallback_stores) == 1

    branch_store = dev_store.fallback_stores[0]
    assert isinstance(branch_store.storage, DeltaStorage)
    assert len(branch_store.fallback_stores) == 0


def test_config_file_attribute_set_when_loaded_from_file(tmp_path: Path) -> None:
    """Test that config_file attribute is set when loading from a TOML file."""
    # Use as_posix() to ensure forward slashes on Windows (TOML-safe)
    dev_path = (tmp_path / "delta_dev").as_posix()

    config_file = tmp_path / "metaxy.toml"
    config_file.write_text(f"""
project = "test-project"
store = "dev"

[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.dev.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{dev_path}"
""")

    config = MetaxyConfig.load(config_file)

    assert config.config_file is not None
    assert config.config_file == config_file.resolve()
    assert config.config_file.name == "metaxy.toml"


def test_config_file_attribute_set_when_auto_discovered(tmp_path: Path) -> None:
    """Test that config_file attribute is set when auto-discovering config."""
    import os

    # Use as_posix() to ensure forward slashes on Windows (TOML-safe)
    dev_path = (tmp_path / "delta_dev").as_posix()

    config_file = tmp_path / "metaxy.toml"
    config_file.write_text(f"""
project = "discovered-project"
store = "dev"

[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.dev.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{dev_path}"
""")

    # Change to tmp_path so auto-discovery finds the config
    original_cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        config = MetaxyConfig.load()

        assert config.config_file is not None
        assert config.config_file == config_file.resolve()
        assert config.project == "discovered-project"
    finally:
        os.chdir(original_cwd)


def test_config_file_attribute_none_when_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that config_file attribute is None when no config file is used."""
    import os

    # Change to an empty directory with no config files
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    original_cwd = os.getcwd()
    try:
        os.chdir(empty_dir)
        # Disable parent search to ensure no config file is found
        config = MetaxyConfig.load(search_parents=False)

        assert config.config_file is None
    finally:
        os.chdir(original_cwd)


def test_config_file_attribute_none_when_created_directly() -> None:
    """Test that config_file attribute is None when config is created directly."""
    config = MetaxyConfig(project="direct-config")

    assert config.config_file is None


def test_metaxy_lock_path_default() -> None:
    """Test that metaxy_lock_path defaults to None."""
    config = MetaxyConfig()

    assert config.metaxy_lock_path is None


def test_lock_file_convention_with_config_file(tmp_path: Path) -> None:
    """Test lock_file checks metaxy.lock next to config file when metaxy_lock_path is None."""
    config_file = tmp_path / "metaxy.toml"
    config_file.write_text('project = "test"')

    config = MetaxyConfig.load(config_file)

    assert config.lock_file == tmp_path / "metaxy.lock"


def test_lock_file_with_config_file_custom_relative_path(tmp_path: Path) -> None:
    """Test lock_file resolves custom relative path from config file directory."""
    config_file = tmp_path / "metaxy.toml"
    config_file.write_text('project = "test"\nmetaxy_lock_path = "locks/external.lock"')

    config = MetaxyConfig.load(config_file)

    assert config.lock_file == tmp_path / "locks" / "external.lock"


def test_lock_file_with_absolute_path(tmp_path: Path) -> None:
    """Test lock_file returns absolute path directly when metaxy_lock_path is absolute."""
    absolute_lock_path = tmp_path / "metaxy.lock"
    config = MetaxyConfig(metaxy_lock_path=str(absolute_lock_path))

    assert config.lock_file == absolute_lock_path


def test_lock_file_none_when_no_config_file() -> None:
    """Test lock_file returns None when no config file and metaxy_lock_path is not set."""
    config = MetaxyConfig()

    assert config.lock_file is None


def test_lock_file_none_when_no_config_file_and_relative_path() -> None:
    """Test lock_file returns None when no config file and metaxy_lock_path is relative."""
    config = MetaxyConfig(metaxy_lock_path="custom.lock")

    assert config.lock_file is None


def test_load_lock_file_no_warning_for_default_config() -> None:
    """load_lock_file does not warn when config has no config file and default lock path."""
    from metaxy.utils.lock_file import load_lock_file

    config = MetaxyConfig()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = load_lock_file(config)

    assert result == []


def test_get_store_error_includes_config_file_path(tmp_path: Path) -> None:
    """Test that get_store error messages include the config file path."""
    # Use as_posix() to ensure forward slashes on Windows (TOML-safe)
    dev_path = (tmp_path / "delta_dev").as_posix()

    config_file = tmp_path / "metaxy.toml"
    config_file.write_text(f"""
project = "test-project"
store = "dev"

[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.dev.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{dev_path}"
""")

    config = MetaxyConfig.load(config_file)

    # Try to get a non-existent store
    with pytest.raises(InvalidConfigError) as exc_info:
        config.get_store("nonexistent")

    error_message = str(exc_info.value)
    assert "nonexistent" in error_message
    assert str(config_file.resolve()) in error_message
    assert "Config file:" in error_message
    assert "METAXY_" in error_message  # Check env var note is included


def test_get_store_error_no_stores_includes_config_file_path(tmp_path: Path) -> None:
    """Test that 'no stores available' error includes config file path."""
    config_file = tmp_path / "metaxy.toml"
    config_file.write_text("""
project = "test-project"
""")

    config = MetaxyConfig.load(config_file)

    # Try to get a store when none are configured
    with pytest.raises(InvalidConfigError) as exc_info:
        config.get_store("dev")

    error_message = str(exc_info.value)
    assert "No Metaxy stores available" in error_message
    assert str(config_file.resolve()) in error_message
    assert "Config file:" in error_message
    assert "METAXY_" in error_message  # Check env var note is included


def test_get_store_error_without_config_file_no_path_in_message(tmp_path: Path) -> None:
    """Test that get_store error doesn't include config file path when not loaded from file."""
    config = MetaxyConfig(
        project="direct-config",
        stores={
            "dev": StoreConfig(
                engine={"type": PolarsEngine},
                storage={"type": DeltaStorage, "location": str(tmp_path / "delta_dev")},
            )
        },
    )

    # Try to get a non-existent store
    with pytest.raises(InvalidConfigError) as exc_info:
        config.get_store("nonexistent")

    error_message = str(exc_info.value)
    assert "nonexistent" in error_message
    assert "Config file:" not in error_message
    # Env var note should still be included
    assert "METAXY_" in error_message


def test_get_store_error_from_config_includes_config_file_path(tmp_path: Path) -> None:
    """Test that from_config errors include the config file path."""
    config_file = tmp_path / "metaxy.toml"
    # Use a Delta store with a path that will fail when opening
    config_file.write_text("""
project = "test-project"
store = "dev"

[stores.dev]
fallback_stores = ["nonexistent_store"]

[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.dev.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "s3://nonexistent-bucket-that-does-not-exist/path"
""")

    config = MetaxyConfig.load(config_file)
    store = config.get_store("dev")

    with pytest.raises(InvalidConfigError) as exc_info:
        _ = store.fallback_stores[0]

    error_message = str(exc_info.value)
    assert "nonexistent_store" in error_message
    assert "not found in config" in error_message
    assert str(config_file.resolve()) in error_message
    assert "Config file:" in error_message
    assert "METAXY_" in error_message


def test_get_store_error_invalid_config_includes_config_file_path(
    tmp_path: Path,
) -> None:
    """Test that config validation errors include the config file path."""
    config_file = tmp_path / "metaxy.toml"
    config_file.write_text("""
project = "test-project"
store = "dev"

[stores.dev.engine]
type = "metaxy.ext.duckdb.engine.DuckDBEngine"
# Missing required database, but add an invalid argument
invalid_field_that_does_not_exist = "should fail"
""")

    config = MetaxyConfig.load(config_file)

    # This should fail when trying to build the engine
    with pytest.raises(InvalidConfigError) as exc_info:
        config.get_store("dev")

    error_message = str(exc_info.value)
    assert "Failed to instantiate store 'dev'" in error_message
    assert str(config_file.resolve()) in error_message
    assert "Config file:" in error_message
    assert "METAXY_" in error_message


def test_get_store_error_fallback_store_instantiation_fails(tmp_path: Path) -> None:
    """Test error when a fallback store fails to instantiate on lazy access."""
    config_file = tmp_path / "metaxy.toml"
    # Use a Delta store with a fallback store that has invalid config
    config_file.write_text("""
project = "test-project"
store = "dev"

[stores.dev]
fallback_stores = ["branch"]

[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.dev.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "s3://valid-bucket/path"

[stores.branch.engine]
type = "metaxy.ext.duckdb.engine.DuckDBEngine"
# DuckDB requires database field, this will fail validation
invalid_field = "should_fail"
""")

    config = MetaxyConfig.load(config_file)
    store = config.get_store("dev")
    assert len(store.fallback_stores) == 1

    with pytest.raises(InvalidConfigError) as exc_info:
        _ = store.fallback_stores[0]

    error_message = str(exc_info.value)
    assert "branch" in error_message
    assert str(config_file.resolve()) in error_message
    assert "Config file:" in error_message
    assert "METAXY_" in error_message
    assert error_message.count("Config file:") == 1


def test_lazy_fallback_does_not_instantiate_unused_stores(tmp_path: Path) -> None:
    """get_store and open succeed even when fallback store config is invalid."""
    config_file = tmp_path / "metaxy.toml"
    db_path = (tmp_path / "dev.duckdb").as_posix()
    config_file.write_text(f"""
project = "test-project"
store = "dev"

[stores.dev]
fallback_stores = ["prod"]

[stores.dev.engine]
type = "metaxy.ext.duckdb.engine.DuckDBEngine"
database = "{db_path}"

[stores.prod.engine]
type = "metaxy.ext.duckdb.engine.DuckDBEngine"
# Invalid config — missing required 'database' field
invalid_field = "should_fail"
""")

    config = MetaxyConfig.load(config_file)
    store = config.get_store("dev")

    with store.open("w"):
        pass


def test_invalid_config_error_attributes() -> None:
    """Test that InvalidConfigError has the expected attributes."""
    import sys
    from pathlib import Path

    # Test with config file
    error = InvalidConfigError("Test message", config_file=Path("/path/to/config.toml"))
    assert error.config_file == Path("/path/to/config.toml")
    assert error.base_message == "Test message"
    assert "Test message" in str(error)
    # Path separators differ between platforms
    if sys.platform == "win32":
        assert "\\path\\to\\config.toml" in str(error)
    else:
        assert "/path/to/config.toml" in str(error)
    assert "METAXY_" in str(error)

    # Test without config file
    error_no_file = InvalidConfigError("Another message")
    assert error_no_file.config_file is None
    assert error_no_file.base_message == "Another message"
    assert "Another message" in str(error_no_file)
    assert "Config file:" not in str(error_no_file)
    assert "METAXY_" in str(error_no_file)


def test_component_config_type_is_imported_lazily() -> None:
    """The engine class is imported when the store is built, not when the config is created."""
    metaxy_config = MetaxyConfig(stores={"bad_store": StoreConfig(engine={"type": "non_existent_package.BadClass"})})

    # Creating the config should succeed (no import yet)
    assert metaxy_config.stores["bad_store"].engine.type == "non_existent_package.BadClass"

    # Accessing the store should fail with an error that includes the store name
    with pytest.raises(InvalidConfigError, match="bad_store") as exc_info:
        metaxy_config.get_store("bad_store")

    # Verify the error message contains useful information
    error_message = str(exc_info.value)
    assert "non_existent_package" in error_message
    assert "bad_store" in error_message


def test_component_config_accepts_class_directly(tmp_path: Path) -> None:
    """Component types can be given as classes and are stored as import paths."""
    config = StoreConfig(
        engine={"type": PolarsEngine},
        storage={"type": DeltaStorage, "location": str(tmp_path / "delta_store")},
    )

    assert config.engine.type == "metaxy.ext.polars.engine.PolarsEngine"
    assert config.storage is not None
    assert config.storage.type == "metaxy.ext.delta.DeltaStorage"
    assert isinstance(config.engine.build(), PolarsEngine)


def test_plugins_respect_metaxy_config_env_var_at_import_time(tmp_path: Path) -> None:
    """Test that sqlalchemy and sqlmodel plugins load config via METAXY_CONFIG at import time.

    These plugins use MetaxyConfig.get(load=True) which should auto-load config
    from METAXY_CONFIG when the global config is not set.
    """
    import subprocess
    import sys

    # Use as_posix() to ensure forward slashes on Windows (TOML-safe)
    dev_path = (tmp_path / "delta_dev").as_posix()

    # Create a config file with a specific project name
    config_file = tmp_path / "metaxy.toml"
    config_file.write_text(f"""
project = "plugin_import_test_project"
store = "dev"

[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.dev.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "{dev_path}"
""")

    # Create a test script that imports the plugins and checks config
    test_script = tmp_path / "test_plugin_import.py"
    test_script.write_text("""
import sys

# Reset any existing config state
from metaxy.config import MetaxyConfig
MetaxyConfig.reset()

# Verify config is not set before calling plugin functions
assert not MetaxyConfig.is_set(), "Config should not be set before plugin call"

# Import and call sqlalchemy plugin function that uses MetaxyConfig.get(load=True)
from metaxy.ext.sqlalchemy.plugin import _get_features_metadata
from metaxy.ext.polars.engine import PolarsEngine
from metaxy.ext.delta import DeltaStorage
from metaxy.metadata_store import MetadataStore
from sqlalchemy import MetaData

store = MetadataStore(engine=PolarsEngine(), storage=DeltaStorage(location="/tmp/test_delta_store"))

# This should trigger MetaxyConfig.get(load=True) and auto-load from METAXY_CONFIG
_get_features_metadata(source_metadata=MetaData(), store=store)

# Now config should be loaded
assert MetaxyConfig.is_set(), "Config should be set after plugin call"
config = MetaxyConfig.get()
assert config.project == "plugin_import_test_project", f"Expected project 'plugin_import_test_project', got '{config.project}'"

print("SUCCESS: Plugin correctly loaded config from METAXY_CONFIG")
""")

    # Run the test script in a subprocess with METAXY_CONFIG set
    result = subprocess.run(
        [sys.executable, str(test_script)],
        env={**dict(__import__("os").environ), "METAXY_CONFIG": str(config_file)},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, f"Script failed:\nstdout: {result.stdout}\nstderr: {result.stderr}"
    assert "SUCCESS" in result.stdout


class TestConfigExtraFeatures:
    """Tests for the extra_features config field."""

    def test_default_empty(self) -> None:
        config = MetaxyConfig()
        assert config.extra_features == []

    def test_from_toml(self, tmp_path: Path) -> None:
        """Verify [[extra_features]] TOML sections parse into list[FeatureSelection]."""
        from metaxy import FeatureSelection

        config_file = tmp_path / "metaxy.toml"
        config_file.write_text("""
project = "my_project"

[[extra_features]]
projects = ["upstream_a"]

[[extra_features]]
projects = ["upstream_b"]
keys = ["shared/feature_x"]
""")
        config = MetaxyConfig.load(config_file)

        assert len(config.extra_features) == 2
        assert config.extra_features[0] == FeatureSelection(projects=["upstream_a"])
        assert config.extra_features[1] == FeatureSelection(projects=["upstream_b"], keys=["shared/feature_x"])

    def test_from_toml_all(self, tmp_path: Path) -> None:
        from metaxy import FeatureSelection

        config_file = tmp_path / "metaxy.toml"
        config_file.write_text("""
project = "my_project"

[[extra_features]]
all = true
""")
        config = MetaxyConfig.load(config_file)

        assert len(config.extra_features) == 1
        assert config.extra_features[0] == FeatureSelection(all=True)


class TestToToml:
    """Tests for to_toml serialization methods."""

    def test_store_config_to_toml(self, tmp_path: Path) -> None:
        """Test StoreConfig.to_toml() produces valid TOML."""
        import tomli

        config = StoreConfig(
            engine={"type": PolarsEngine},
            storage={"type": DeltaStorage, "location": str(tmp_path / "delta_store")},
        )

        toml_str = config.to_toml()

        # Parse the TOML back
        parsed = tomli.loads(toml_str)

        assert parsed["engine"] == {"type": "metaxy.ext.polars.engine.PolarsEngine"}
        assert parsed["storage"] == {
            "type": "metaxy.ext.delta.DeltaStorage",
            "location": str(tmp_path / "delta_store"),
        }
        assert StoreConfig.model_validate(parsed) == config

    def test_store_config_to_toml_with_fallback_stores(self, tmp_path: Path) -> None:
        """Test StoreConfig.to_toml() handles lists correctly."""
        import tomli

        config = StoreConfig(
            engine={"type": PolarsEngine},
            storage={"type": DeltaStorage, "location": str(tmp_path / "delta_store")},
            fallback_stores=["prod", "staging"],
        )

        toml_str = config.to_toml()
        parsed = tomli.loads(toml_str)

        assert parsed["fallback_stores"] == ["prod", "staging"]

    def test_metaxy_config_to_toml(self, tmp_path: Path) -> None:
        """Test MetaxyConfig.to_toml() produces valid TOML."""
        import tomli

        config = MetaxyConfig(
            store="dev",
            project="test_project",
            stores={
                "dev": StoreConfig(
                    engine={"type": PolarsEngine},
                    storage={"type": DeltaStorage, "location": str(tmp_path / "delta_dev")},
                ),
            },
        )

        toml_str = config.to_toml()
        parsed = tomli.loads(toml_str)

        assert parsed["store"] == "dev"
        assert parsed["project"] == "test_project"
        assert parsed["stores"]["dev"]["engine"]["type"] == "metaxy.ext.polars.engine.PolarsEngine"

    def test_metaxy_config_to_toml_removes_none_values(self) -> None:
        """Test MetaxyConfig.to_toml() removes None values (TOML doesn't support them)."""
        import tomli

        config = MetaxyConfig(store="dev", locked=None)

        toml_str = config.to_toml()
        parsed = tomli.loads(toml_str)

        assert "locked" not in parsed

    def test_metaxy_config_to_toml_roundtrip(self, tmp_path: Path) -> None:
        """Test that to_toml() output can be loaded back."""

        original = MetaxyConfig(
            store="staging",
            project="roundtrip_test",
            entrypoints=["my_features"],
            stores={
                "staging": StoreConfig(
                    engine={"type": PolarsEngine},
                    storage={"type": DeltaStorage, "location": str(tmp_path / "staging")},
                ),
                "prod": StoreConfig(
                    engine={"type": PolarsEngine},
                    storage={"type": DeltaStorage, "location": str(tmp_path / "prod")},
                ),
            },
        )

        # Serialize to TOML
        toml_str = original.to_toml()

        # Write to file and reload
        config_file = tmp_path / "metaxy.toml"
        config_file.write_text(toml_str)

        reloaded = MetaxyConfig.load(config_file)

        assert reloaded.store == original.store
        assert reloaded.project == original.project
        assert reloaded.entrypoints == original.entrypoints
        assert set(reloaded.stores.keys()) == set(original.stores.keys())


class TestConfigInheritance:
    """Tests for config inheritance via the `extend` field."""

    ENGINE_TYPE = "metaxy.ext.polars.engine.PolarsEngine"
    STORAGE_TYPE = "metaxy.ext.delta.DeltaStorage"

    def test_child_overrides_parent(self, tmp_path: Path) -> None:
        parent = tmp_path / "parent.toml"
        parent.write_text('project = "parent_proj"\nstore = "parent_store"\n')

        child = tmp_path / "child.toml"
        child.write_text('extend = "parent.toml"\nproject = "child_proj"\n')

        config = MetaxyConfig.load(child)

        assert config.project == "child_proj"
        assert config.store == "parent_store"

    def test_parent_provides_defaults(self, tmp_path: Path) -> None:
        parent = tmp_path / "parent.toml"
        parent.write_text('project = "base"\ntheme = "dark"\n')

        child = tmp_path / "child.toml"
        child.write_text('extend = "parent.toml"\n')

        config = MetaxyConfig.load(child)

        assert config.project == "base"
        assert config.theme == "dark"

    def test_stores_merged(self, tmp_path: Path) -> None:
        parent = tmp_path / "parent.toml"
        parent.write_text(
            f'[stores.shared.engine]\ntype = "{self.ENGINE_TYPE}"\n'
            f'[stores.shared.storage]\ntype = "{self.STORAGE_TYPE}"\nlocation = "/shared"\n'
            f'[stores.parent_only.engine]\ntype = "{self.ENGINE_TYPE}"\n'
            f'[stores.parent_only.storage]\ntype = "{self.STORAGE_TYPE}"\nlocation = "/parent"\n'
        )

        child = tmp_path / "child.toml"
        child.write_text(
            f'extend = "parent.toml"\n'
            f'[stores.shared.engine]\ntype = "{self.ENGINE_TYPE}"\n'
            f'[stores.shared.storage]\ntype = "{self.STORAGE_TYPE}"\nlocation = "/child"\n'
        )

        config = MetaxyConfig.load(child)

        assert "shared" in config.stores
        assert "parent_only" in config.stores
        assert config.get_store("shared").storage == DeltaStorage(location="/child")
        assert config.get_store("parent_only").storage == DeltaStorage(location="/parent")

    def test_entrypoints_appended_when_set(self, tmp_path: Path) -> None:
        parent = tmp_path / "parent.toml"
        parent.write_text('entrypoints = ["parent.module"]\n')

        child = tmp_path / "child.toml"
        child.write_text('extend = "parent.toml"\nentrypoints = ["child.module"]\n')

        config = MetaxyConfig.load(child)

        assert config.entrypoints == ["parent.module", "child.module"]

    def test_entrypoints_inherited_when_unset(self, tmp_path: Path) -> None:
        parent = tmp_path / "parent.toml"
        parent.write_text('entrypoints = ["parent.module"]\n')

        child = tmp_path / "child.toml"
        child.write_text('extend = "parent.toml"\nproject = "child"\n')

        config = MetaxyConfig.load(child)

        assert config.entrypoints == ["parent.module"]

    def test_config_file_points_to_child(self, tmp_path: Path) -> None:
        parent = tmp_path / "parent.toml"
        parent.write_text('project = "base"\n')

        child = tmp_path / "child.toml"
        child.write_text('extend = "parent.toml"\n')

        config = MetaxyConfig.load(child)

        assert config.config_file == child.resolve()

    def test_relative_path_resolution(self, tmp_path: Path) -> None:
        sub = tmp_path / "sub"
        sub.mkdir()
        parent = tmp_path / "parent.toml"
        parent.write_text('project = "base"\n')

        child = sub / "child.toml"
        child.write_text('extend = "../parent.toml"\n')

        config = MetaxyConfig.load(child)

        assert config.project == "base"
        assert config.config_file == child.resolve()

    def test_circular_inheritance(self, tmp_path: Path) -> None:
        a = tmp_path / "a.toml"
        b = tmp_path / "b.toml"
        a.write_text('extend = "b.toml"\n')
        b.write_text('extend = "a.toml"\n')

        with pytest.raises(InvalidConfigError, match="Circular config inheritance"):
            MetaxyConfig.load(a)

    def test_multi_level_inheritance(self, tmp_path: Path) -> None:
        grandparent = tmp_path / "grandparent.toml"
        grandparent.write_text('project = "gp"\ntheme = "gp_theme"\nstore = "gp_store"\n')

        parent = tmp_path / "parent.toml"
        parent.write_text('extend = "grandparent.toml"\ntheme = "parent_theme"\n')

        child = tmp_path / "child.toml"
        child.write_text('extend = "parent.toml"\nstore = "child_store"\n')

        config = MetaxyConfig.load(child)

        assert config.project == "gp"
        assert config.theme == "parent_theme"
        assert config.store == "child_store"

    def test_extend_only(self, tmp_path: Path) -> None:
        parent = tmp_path / "parent.toml"
        parent.write_text('project = "inherited"\nstore = "prod"\nentrypoints = ["mod.a"]\n')

        child = tmp_path / "child.toml"
        child.write_text('extend = "parent.toml"\n')

        config = MetaxyConfig.load(child)

        assert config.project == "inherited"
        assert config.store == "prod"
        assert config.entrypoints == ["mod.a"]

    def test_ext_plugin_config_inherited(self, tmp_path: Path) -> None:
        """Parent's ext plugin config (including extra fields) is inherited."""
        parent = tmp_path / "parent.toml"
        parent.write_text("[ext.myplugin]\nenable = true\ncustom_a = true\ncustom_b = true\n")

        child = tmp_path / "child.toml"
        child.write_text('extend = "parent.toml"\nproject = "child"\n')

        config = MetaxyConfig.load(child)

        assert "myplugin" in config.ext
        assert config.ext["myplugin"].enable is True
        assert config.ext["myplugin"].model_extra
        assert config.ext["myplugin"].model_extra["custom_a"] is True
        assert config.ext["myplugin"].model_extra["custom_b"] is True

    def test_ext_plugin_config_shallow_merged(self, tmp_path: Path) -> None:
        """Child ext entry replaces parent's entry for the same key (shallow merge)."""
        parent = tmp_path / "parent.toml"
        parent.write_text("[ext.myplugin]\nenable = true\ncustom_a = true\ncustom_b = true\n")

        child = tmp_path / "child.toml"
        child.write_text('extend = "parent.toml"\n[ext.myplugin]\ncustom_a = false\n')

        config = MetaxyConfig.load(child)

        # Child's myplugin replaces parent's entirely — only child's fields are present
        assert config.ext["myplugin"].enable is False  # default, not parent's True
        assert config.ext["myplugin"].model_extra == {"custom_a": False}

    def test_ext_child_adds_new_plugin(self, tmp_path: Path) -> None:
        """Child can add new plugins while preserving parent's plugins."""
        parent = tmp_path / "parent.toml"
        parent.write_text("[ext.myplugin]\nenable = false\ncustom_setting = true\n")

        child = tmp_path / "child.toml"
        child.write_text('extend = "parent.toml"\n[ext.otherplugin]\nenable = false\n')

        config = MetaxyConfig.load(child)

        assert "myplugin" in config.ext
        assert config.ext["myplugin"].model_extra
        assert config.ext["myplugin"].model_extra["custom_setting"] is True
        assert "otherplugin" in config.ext


def test_env_var_store_config_merged_with_parent_via_extend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Env var providing store config fields should merge with parent's store type via extend."""
    engine_type = "metaxy.ext.polars.engine.PolarsEngine"
    parent = tmp_path / "parent.toml"
    parent.write_text(
        f'[stores.prod.engine]\ntype = "{engine_type}"\n'
        '[stores.prod.storage]\ntype = "metaxy.ext.delta.DeltaStorage"\nlocation = "/default"\n'
    )

    child = tmp_path / "child.toml"
    child.write_text('extend = "parent.toml"\nproject = "child"\n')

    monkeypatch.setenv("METAXY_STORES__PROD__STORAGE__LOCATION", "/from-env")

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config = MetaxyConfig.load(child)

    assert config.stores["prod"].engine.type == engine_type
    assert config.get_store("prod").storage == DeltaStorage(location="/from-env")


def test_enable_map_datatype_property_is_deprecated() -> None:
    """The deprecated enable_map_datatype property warns on access and always returns True."""
    config = MetaxyConfig()
    with pytest.warns(DeprecationWarning, match="will be removed in Metaxy 0.3.0"):
        assert config.enable_map_datatype is True  # ty: ignore[deprecated]


def test_enable_map_datatype_config_key_is_deprecated_noop() -> None:
    """Passing the deprecated enable_map_datatype setting warns but is accepted as a no-op."""
    with pytest.warns(DeprecationWarning, match="will be removed in Metaxy 0.3.0"):
        config = MetaxyConfig.model_validate({"enable_map_datatype": True})
    assert "enable_map_datatype" not in config.model_dump()


def test_enable_map_datatype_cannot_be_disabled() -> None:
    """Setting enable_map_datatype to False is rejected."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="cannot be disabled"):
        MetaxyConfig.model_validate({"enable_map_datatype": False})
