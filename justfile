fmt:
    dprint fmt

ruff:
    uv run ruff check --fix
    uv run ruff format

typecheck:
    uv run ty check

sync:
    uv sync --all-extras --all-groups

new-worktree branch:
    #!/usr/bin/env bash
    set -euxo pipefail
    git worktree add ../worktrees/metaxy-{{branch}} origin/$(git branch --show-current)
    cd ../worktrees/metaxy-{{branch}}
    direnv allow
    eval "$(direnv export bash)"
    git checkout -b {{branch}}
    gt track {{branch}}

claude:
    claude --dangerously-skip-permissions --verbose

# Resolve GitHub issue with Claude in an independent git worktree
claude-resolve number prompt="":
    #!/usr/bin/env bash
    set -euxo pipefail
    git worktree add ../worktrees/metaxy-gh-{{number}} origin/main
    cd ../worktrees/metaxy-gh-{{number}}
    direnv allow
    eval "$(direnv export bash)"
    git checkout -b gt-{{number}}
    gt track gt-{{number}}
    claude --dangerously-skip-permissions "Resolve GitHub issue #{{number}} (do not create commits). {{prompt}}"

# Create a GitHub issue with Claude and start working on it in an independent git worktree
claude-draft-solution branch prompt:
    #!/usr/bin/env bash
    set -euxo pipefail
    git worktree add ../worktrees/metaxy-{{branch}} origin/main
    cd ../worktrees/metaxy-{{branch}}
    direnv allow
    eval "$(direnv export bash)"
    git checkout -b {{branch}}
    gt track {{branch}}
    claude --dangerously-skip-permissions "{{prompt}}. create a new GitHub issue if this is a new problem -- do not ask for confirmation, I explicitly allow creating it, or search for existing one if the issue number was not mentioned. @agent-planner a plan together with @agent-python-dev. Wait for my confirmation before proceeding with the implementation. Do not create commits."

claude-resolve-conflicts prompt="":
    claude --dangerously-skip-permissions -p "resolve git conflicts. If really in doubt, ask the user for help. {{prompt}}"

# Regenerate docs/.generated, which pages include with snippets. `dagger generate` runs the same generator.
docs-generate:
    uv run --group docs metaxy-docs-generate

# Place the paper and the slides page below docs/. `dagger api call docs site` also builds the slide deck.
docs-mounts:
    rm -rf docs/slides docs/publications
    mkdir -p docs/slides/2026-introducing-metaxy docs/publications
    cp slides/2026-introducing-metaxy/intro.md docs/slides/2026-introducing-metaxy/
    cp -r publications/2026-introducing-metaxy docs/publications/

docs-build: docs-generate docs-mounts
    uv run --group docs zensical build --clean --strict

docs-serve: docs-generate docs-mounts
    uv run --group docs zensical serve

docs-publish version: docs-generate docs-mounts
    git branch -D gh-pages
    git fetch origin gh-pages
    uv run --group docs --all-extras mike deploy --push --update-aliases {{version}}

test-and-submit:
    just ruff
    just typecheck
    uv run pytest --snapshot-update
    dprint fmt
    git add .
    gt modify
    gt sync
    gt ss --no--interactive

init-example name:
    uv init --lib --name {{name}} examples/{{name}}
    uv add --project examples ./examples/{{name}}
    uv add --project ./examples/{{name}} . --editable

# Preview unreleased changelog entries
changelog-preview:
    git cliff --unreleased --strip all

changelog tag="":
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -n "{{tag}}" ]; then
        git cliff --unreleased --tag "{{tag}}" --prepend CHANGELOG.md
    else
        git cliff --unreleased --prepend CHANGELOG.md
    fi

# Create a release (version auto-detected from commits, or manually specified)
release bump="" message="":
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -n "{{bump}}" ]; then
        uv version --bump {{bump}}
    else
        uv version "$(git cliff --bumped-version | sed 's/^v//')"
    fi
    version="v$(uv version --short)"
    echo "__version__ = \"$(uv version --short)\"" > src/metaxy/_version.py
    if [ -n "{{message}}" ]; then
        git cliff --unreleased --tag "$version" --with-tag-message "{{message}}" --prepend CHANGELOG.md
    else
        git cliff --unreleased --tag "$version" --prepend CHANGELOG.md
    fi

# Create an annotated tag for the current version, opening the editor for the message
tag message="":
    #!/usr/bin/env bash
    set -euo pipefail
    version="v$(uv version --short)"
    if [ -n "{{message}}" ]; then
        git tag --annotate --cleanup=verbatim --message "{{message}}" --edit "$version"
    else
        git tag --annotate --cleanup=verbatim --message "" --edit "$version"
    fi

# Update snapshots for all examples or specific examples
example-snapshot-update *EXAMPLES:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -z "{{EXAMPLES}}" ]; then
        # Update all examples
        uv run pytest tests/examples/test_example_snapshots.py --snapshot-update -v
    else
        # Update specific examples by using -k pattern matching
        for example in {{EXAMPLES}}; do
            uv run pytest tests/examples/test_example_snapshots.py -k "${example}" --snapshot-update -v
        done
    fi

# Run example snapshot tests
test-example-snapshots:
    uv run pytest tests/examples/test_example_snapshots.py -v
