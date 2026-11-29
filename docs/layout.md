# Repository layout

The repository has one site boundary. `site/` contains the frontend and its
generated static inputs. Notebook source stays in `topics/` and enters the site
only through the article export command. The SvelteKit build does not scan the
repository root or the topic directories directly.

## Top-level folders

| Folder         | Kind            | What belongs there                                                               |
| -------------- | --------------- | -------------------------------------------------------------------------------- |
| `site/`        | site            | SvelteKit source, frontend tests, static site assets, and ignored built articles |
| `topics/`      | notebook source | One directory per topic: articles, the modules they import, data, and tests      |
| `lib/`         | notebook source | quire, the workspace member that runs articles; it holds no articles             |
| `scripts/`     | tooling         | Catalog validation, frontend data generation, and article builds                 |
| `.github/`     | tooling         | CI and GitHub Pages deployment workflows, and the contributing guide             |
| `docs/`        | other           | Architecture and operator documentation; it is not site content                  |
| `.ruff_cache/` | other           | Ignored Ruff analysis cache; never part of a build input                         |

The table covers repository content and the generated cache that can appear at
the repository root. Git metadata, virtual environments, and agent credentials
are checkout-local infrastructure rather than repository folders and are not
part of this layout.

## Top-level files

| File                        | Kind    | Purpose                                                         |
| --------------------------- | ------- | --------------------------------------------------------------- |
| `notebooks.toml`            | tooling | Catalog source: selects the notebook lessons the site publishes |
| `pyproject.toml`, `uv.lock` | tooling | Python dependencies and their locked graph                      |
| `mise.toml`                 | tooling | Pinned developer tools and repository tasks                     |
| `readme.md`                 | other   | What the project is and where to start                          |
| `LICENSE`                   | other   | Licence of the repository's own code                            |

## Build boundary

The site build path is narrow:

```text
topics/ + notebooks.toml
        │
        ├─ scripts/notebooks_manifest.py ──> site/src/lib/catalog.generated.ts
        └─ scripts/export_notebooks.py ────> site/.articles/ (generated)
                                                        │
site/src/ + site/static/ ──────────────────────────────┘
                              └─> site/build/ (generated deploy artifact)
```

`site/.articles/`, `site/build/`, `site/.svelte-kit/`, and `site/node_modules/`
are ignored generated or installed content. Do not place notebook source,
research notes, native build output, or documentation under `site/`. Add those
files to `topics/` or the appropriate tooling/documentation folder instead.
