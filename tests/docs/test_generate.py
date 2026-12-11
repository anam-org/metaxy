"""Tests for the documentation content generator."""

from __future__ import annotations

from pathlib import Path

import pytest
from metaxy_docs.generate import generate

EXAMPLES_DIR = Path("examples")


def write_page(path: Path, front_matter: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\n{front_matter}---\n\n{body}")


@pytest.fixture
def docs_dir(tmp_path: Path) -> Path:
    """A docs directory with a section index that lists its child pages."""
    docs = tmp_path / "docs"
    write_page(
        docs / "section" / "index.md",
        "title: Section\ngenerated:\n  children:\n    kind: child-pages\n",
        '# Section\n\n--8<-- ".generated/section/index/children.md"\n',
    )
    write_page(docs / "section" / "page.md", "title: Page\n", "# A Page\n")
    write_page(docs / "section" / "nested" / "index.md", "title: Nested\n", "# Nested Section\n")
    write_page(docs / "other.md", "title: Other\n", "# Other\n")
    return docs


def test_generate_renders_blocks_to_page_paths(docs_dir: Path) -> None:
    generate(docs_dir, EXAMPLES_DIR)

    assert (docs_dir / ".generated" / "section" / "index" / "children.md").read_text() == (
        "- [Nested Section](./nested/index.md)\n- [A Page](./page.md)\n"
    )
    assert sorted(p.name for p in (docs_dir / ".generated").rglob("*.md")) == ["children.md"]


def test_generate_removes_stale_output(docs_dir: Path) -> None:
    stale = docs_dir / ".generated" / "removed" / "block.md"
    stale.parent.mkdir(parents=True)
    stale.write_text("stale\n")

    generate(docs_dir, EXAMPLES_DIR)

    assert not stale.exists()


def test_generate_ignores_pages_in_hidden_directories(docs_dir: Path) -> None:
    write_page(docs_dir / ".hidden" / "page.md", "generated:\n  block:\n    kind: unknown\n", "")

    generate(docs_dir, EXAMPLES_DIR)


def test_generate_rejects_unknown_kind(docs_dir: Path) -> None:
    write_page(docs_dir / "bad.md", "generated:\n  block:\n    kind: unknown\n", "")

    with pytest.raises(ValueError, match="unknown generated block kind 'unknown'"):
        generate(docs_dir, EXAMPLES_DIR)


def test_generate_config_block(docs_dir: Path) -> None:
    write_page(
        docs_dir / "config.md",
        "generated:\n  config:\n    kind: config\n    class: metaxy.config.MetaxyConfig\n",
        "",
    )

    generate(docs_dir, EXAMPLES_DIR)

    assert (docs_dir / ".generated" / "config" / "config.md").read_text().startswith("::: metaxy.config.MetaxyConfig\n")


@pytest.fixture
def storage_support_docs_dir(docs_dir: Path) -> Path:
    """Pages of the DuckDB and Polars engines and of the Delta Lake and DuckLake storages."""
    engines = {
        "engines/duckdb.md": "metaxy.ext.duckdb.engine.DuckDBEngine",
        "engines/polars.md": "metaxy.ext.polars.engine.PolarsEngine",
    }
    storages = {
        "storage/delta.md": "metaxy.ext.delta.DeltaStorage",
        "storage/ducklake.md": "metaxy.ext.ducklake.DuckLakeStorage",
    }
    for page, engine in engines.items():
        write_page(docs_dir / page, f"generated:\n  storages:\n    kind: engine-storages\n    engine: {engine}\n", "")
    for page, storage in storages.items():
        write_page(docs_dir / page, f"generated:\n  engines:\n    kind: storage-engines\n    storage: {storage}\n", "")
    return docs_dir


def test_generate_engine_storages_block_without_native_storage(storage_support_docs_dir: Path) -> None:
    generate(storage_support_docs_dir, EXAMPLES_DIR)

    assert (storage_support_docs_dir / ".generated" / "engines" / "polars" / "storages.md").read_text() == (
        "## Supported Storage Formats\n\n"
        "The engine supports the following storages with its default [connectors](./connectors.md):\n\n"
        "| Storage | Connector | Access |\n"
        "| --- | --- | --- |\n"
        "| [`DeltaStorage`](../storage/delta.md) "
        "| [`PolarsDeltaConnector`][metaxy.ext.polars.connectors.delta.PolarsDeltaConnector] | read and write |\n"
    )


def test_generate_storage_engines_block(storage_support_docs_dir: Path) -> None:
    generate(storage_support_docs_dir, EXAMPLES_DIR)

    assert (storage_support_docs_dir / ".generated" / "storage" / "ducklake" / "engines.md").read_text() == (
        "## Compatible Query Engines\n\n"
        "The following query engines support this storage:\n\n"
        "| Query Engine | Connector | Access |\n"
        "| --- | --- | --- |\n"
        "| [`DuckDBEngine`](../engines/duckdb.md) "
        "| [`DuckDBDuckLakeConnector`][metaxy.ext.duckdb.connectors.ducklake.DuckDBDuckLakeConnector] | read and write |\n"
    )


def test_generate_marks_read_only_support(storage_support_docs_dir: Path) -> None:
    generate(storage_support_docs_dir, EXAMPLES_DIR)

    assert (
        "| [`DuckDBEngine`](../engines/duckdb.md) "
        "| [`DuckDBDeltaReadOnlyConnector`][metaxy.ext.duckdb.connectors.delta.DuckDBDeltaReadOnlyConnector] | read only |"
    ) in (storage_support_docs_dir / ".generated" / "storage" / "delta" / "engines.md").read_text()


def test_generate_example_file_block_writes_patched_file(docs_dir: Path) -> None:
    write_page(
        docs_dir / "example.md",
        "generated:\n"
        "  features:\n"
        "    kind: example-file\n"
        "    example: aggregation\n"
        "    path: pipeline.py\n"
        "    patches: [patches/01_update_audio_provenance.patch]\n",
        "",
    )

    generate(docs_dir, EXAMPLES_DIR)

    patched = docs_dir / ".generated" / "example-files" / "example-aggregation" / "pipeline_v2.py"
    assert patched.read_text() != (EXAMPLES_DIR / "example-aggregation" / "pipeline.py").read_text()
    assert (
        '--8<-- ".generated/example-files/example-aggregation/pipeline_v2.py"'
        in (docs_dir / ".generated" / "example" / "features.md").read_text()
    )


def test_generate_engine_storages_block_without_external_storage(docs_dir: Path) -> None:
    """ClickHouse documented next to DuckLake only, which it does not support."""
    write_page(
        docs_dir / "engines" / "clickhouse.md",
        "generated:\n  storages:\n    kind: engine-storages\n    engine: metaxy.ext.clickhouse.engine.ClickHouseEngine\n",
        "",
    )
    write_page(
        docs_dir / "storage" / "ducklake.md",
        "generated:\n  engines:\n    kind: storage-engines\n    storage: metaxy.ext.ducklake.DuckLakeStorage\n",
        "",
    )

    generate(docs_dir, EXAMPLES_DIR)

    assert (docs_dir / ".generated" / "engines" / "clickhouse" / "storages.md").read_text() == ""


def test_generate_engine_storages_block_with_native_storage(storage_support_docs_dir: Path) -> None:
    generate(storage_support_docs_dir, EXAMPLES_DIR)

    assert (
        (storage_support_docs_dir / ".generated" / "engines" / "duckdb" / "storages.md")
        .read_text()
        .startswith(
            "## Supported Storage Formats\n\nBesides its native storage, the engine supports the following external storages"
        )
    )
