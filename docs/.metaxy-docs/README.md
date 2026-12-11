# metaxy-docs

Documentation tooling for Metaxy: the content generator and the griffe extensions that mkdocstrings loads.

## Generated content

Some documentation content is generated from the code and the examples: configuration, CLI and MCP references, example source files, outputs and feature graphs, and child page lists.
A page declares its generated blocks under the `generated` key of its front matter, and includes each block with a snippet:

```markdown
---
title: "Basic Example"
generated:
  graph:
    kind: example-graph
    example: basic
    scenario: Setup upstream data
---

--8<-- ".generated/examples/basic/graph.md"
```

The generator renders each block to `docs/.generated/<page path>/<name>.md`.
The output is committed, so the site builds without running the generator.

Run it with `just docs-generate`, or with `dagger generate`.
The `docs-content/stale` Dagger check fails when the committed output is out of date.

## Block kinds

| Kind | Options | Renders |
| --- | --- | --- |
| `example-source-link` | `example`, `button`, `text` | Link to the example source on GitHub |
| `example-scenarios` | `example` | Scenarios of the example runbook |
| `example-file` | `example`, `path`, `patches`, `linenos` | Source file, after the patches if given |
| `example-patch` | `example`, `path` | Patch, with the feature graph diff if available |
| `example-patch-with-diff` | `example`, `path`, `scenario`, `step` | Patch and feature graph diff in tabs |
| `example-output` | `example`, `scenario`, `step`, `show_command` | Recorded command output |
| `example-graph` | `example`, `scenario`, `step`, `direction`, `features`, `show_field_deps` | Feature graph |
| `example-graph-diff` | `example`, `scenario`, `step` | Feature graph diff of a patch |
| `config` | `class`, `header_level`, `exclude_fields`, `path_prefix` | Configuration class reference with TOML and environment variable examples |
| `mcp-tools` | `module_path`, `server_attr`, `header_level` | MCP server tools reference |
| `cli` | `module` and the options of `cyclopts.docs.markdown.generate_markdown_docs` | CLI reference |
| `child-pages` | | Links to the pages next to and below the page |

Example outputs come from the `.example.result.json` files that the example tests record.
