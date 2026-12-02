"""Generate the documentation content that pages include with snippets.

A page declares its generated blocks under the `generated` key of its front matter.
Each block has a name and a `kind`; the other keys are options for that kind:

```yaml
generated:
  graph:
    kind: example-graph
    example: basic
    scenario: Initial pipeline run
```

Each block is rendered to `.generated/<page path without .md>/<name>.md` in the docs
directory, and the page includes it with `--8<-- ".generated/<page>/<name>.md"`.
The whole `.generated` directory is rewritten on each run.

Kinds:

- `example-<directive>`: example content, see `ExampleGenerator.render`
- `config`: reference of a configuration class
- `mcp-tools`: reference of the MCP server tools
- `cli`: reference of a cyclopts CLI app
- `child-pages`: links to the pages next to and below the page
- `engine-storages`: the documented storages that a compute engine supports, see `metaxy_docs.storage_support`
- `storage-engines`: the documented compute engines that support a storage
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import yaml
from cyclopts.docs.markdown import generate_markdown_docs
from cyclopts.utils import import_app

from metaxy_docs.config import render_config
from metaxy_docs.examples import ExampleGenerator
from metaxy_docs.mcp import render_mcp_tools
from metaxy_docs.storage_support import ENGINE_KIND, STORAGE_KIND, StorageSupport

GENERATED_DIR = ".generated"


def read_front_matter(page: Path) -> dict[str, Any]:
    text = page.read_text()
    if not text.startswith("---\n"):
        return {}
    return yaml.safe_load(text[4 : text.index("\n---\n", 4)]) or {}


def _page_title(page: Path) -> str:
    for line in page.read_text().splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return page.stem.replace("-", " ").title()


def render_child_pages(page: Path) -> str:
    """Links to the sections below the page's directory, then to the other pages next to it."""
    entries = sorted(page.parent.iterdir())
    sections = [
        f"- [{_page_title(entry / 'index.md')}](./{entry.name}/index.md)"
        for entry in entries
        if entry.is_dir() and (entry / "index.md").exists()
    ]
    pages = [
        f"- [{_page_title(entry)}](./{entry.name})"
        for entry in entries
        if entry.is_file() and entry.suffix == ".md" and entry.name != "index.md"
    ]
    return "\n".join(sections + pages)


def render_cli(options: dict[str, Any]) -> str:
    return generate_markdown_docs(import_app(options.pop("module")), no_root_title=True, **options)


def render_block(spec: dict[str, Any], page: Path, examples: ExampleGenerator, storage_support: StorageSupport) -> str:
    options = dict(spec)
    kind = options.pop("kind")
    if kind == ENGINE_KIND:
        return storage_support.render_engine(page, options["engine"])
    if kind == STORAGE_KIND:
        return storage_support.render_storage(page, options["storage"])
    if kind.startswith("example-"):
        return examples.render(kind.removeprefix("example-"), options)
    if kind == "config":
        return render_config(options)
    if kind == "mcp-tools":
        return render_mcp_tools(**options)
    if kind == "cli":
        return render_cli(options)
    if kind == "child-pages":
        return render_child_pages(page)
    raise ValueError(f"{page}: unknown generated block kind {kind!r}")


def generate(docs_dir: Path, examples_dir: Path) -> None:
    output_dir = docs_dir / GENERATED_DIR
    if output_dir.exists():
        shutil.rmtree(output_dir)
    examples = ExampleGenerator(examples_dir, docs_dir=docs_dir, files_dir=output_dir / "example-files")
    blocks = [
        (page, name, spec)
        for page in sorted(docs_dir.rglob("*.md"))
        if not any(part.startswith(".") for part in page.relative_to(docs_dir).parts)
        for name, spec in read_front_matter(page).get("generated", {}).items()
    ]
    storage_support = StorageSupport()
    for page, _, spec in blocks:
        storage_support.register(page, spec)
    for page, name, spec in blocks:
        target = output_dir / page.relative_to(docs_dir).with_suffix("") / f"{name}.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        content = render_block(spec, page, examples, storage_support).strip("\n")
        target.write_text(f"{content}\n" if content else "")


def main() -> None:
    generate(Path("docs"), Path("examples"))


if __name__ == "__main__":
    main()
