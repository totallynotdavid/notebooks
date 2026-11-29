# Architecture

Notebooks is one Python project. Each directory under `topics/` holds one topic:
its articles, the modules they import, their data and their tests. The root
`pyproject.toml` lists the dependencies of every article and the development
tools, and `uv.lock` locks them. `lib/quire` is the one workspace member,
because it is a tool with its own command and tests rather than topic code.

[`lib/quire`](../lib/quire/src/quire) runs a Markdown article. It splits the
file into prose and `python` fences
([`document.py`](../lib/quire/src/quire/document.py)), runs the fences in one
namespace and captures what each prints and returns
([`execute.py`](../lib/quire/src/quire/execute.py)), and encodes the values as
markdown, text or chart specs
([`outputs.py`](../lib/quire/src/quire/outputs.py),
[`plot.py`](../lib/quire/src/quire/plot.py)). It writes one JSON document per
article; see [articles](articles.md).

## Notebook sources

A notebook lives in the directory of its topic, next to the modules and data it
reads. quire runs an article with the article's directory as its working
directory and first import path, so `import tsunamis` in
`topics/geophysics/fault_to_tsunami.md` finds `topics/geophysics/tsunamis/`.
Topic code is not installed. A topic's tests and its `python -m` refresh scripts
run from the topic directory for the same reason.

The catalog in [`notebooks.toml`](../notebooks.toml) is the source of truth for
the site. Each `[[topics]]` table names a directory under `topics/` by its id
and gives the topic a title and summary, and each `[[topics.notebooks]]` entry
gives a notebook's id, title, file and summary. A notebook's slug is
`topic-id/notebook-id`. The site publishes every notebook in the catalog.

Everything is English: articles, catalog titles and summaries, the site's
interface, file and module names, and code.

[`scripts/notebooks_manifest.py`](../scripts/notebooks_manifest.py) reads the
catalog, checks ids and paths, and writes the typed frontend data to
[`site/src/lib/catalog.generated.ts`](../site/src/lib/catalog.generated.ts).
Each notebook receives a source URL to the repository.

## Export pipeline

[`scripts/export_notebooks.py`](../scripts/export_notebooks.py) owns validation,
catalog generation, and article builds. The `validate` command checks only the
manifest. The `data` command regenerates the frontend catalog, and
`data --check` fails when the committed catalog is out of date without writing
it. The `export` command does not touch the catalog. It runs each article with
`quire build` and writes its document to `site/.articles/<slug>.json`. An
article whose fence raises fails the command, and its document is not written.

```text
notebooks.toml
      |
      v
notebooks_manifest.py ----> catalog.generated.ts ----> Svelte components
      |
      v
export_notebooks.py ------> site/.articles ----------> article route
```

## Site

[`site/src/routes/+page.svelte`](../site/src/routes/+page.svelte) renders the
catalog. It loads the generated site data, applies the search and topic filters
from [`site/src/lib/filters.ts`](../site/src/lib/filters.ts), and groups the
notebooks by topic. Each card links to the notebook's article page.

The route [`[topic]/[id]`](../site/src/routes/[topic]/[id]/+page.server.ts)
prerenders one page per article. At build time,
[`site/src/lib/server/article.ts`](../site/src/lib/server/article.ts) reads the
article's document, renders prose with markdown-it and KaTeX
([`math.ts`](../site/src/lib/server/math.ts)), and highlights code with Shiki.
The page ships no Python and no markdown parser. A figure whose spec exceeds 16
KB leaves the page data: the route
[`figures/[figure].json`](../site/src/routes/[topic]/[id]/figures/[figure].json/+server.ts)
prerenders it as its own file, and
[`LazyFigure.svelte`](../site/src/lib/components/article/LazyFigure.svelte)
reserves its estimated height and fetches it a screen before it scrolls into
view. In the browser,
[`PlotFigure.svelte`](../site/src/lib/components/article/PlotFigure.svelte)
draws each chart spec with Observable Plot
([`plot.ts`](../site/src/lib/article/plot.ts)), with the colors of the site
theme, and plays its frames.

An article's parameters ([`parameter.py`](../lib/quire/src/quire/parameter.py))
reach the page as the document's `parameters` and `values`. The page holds the
current value of each parameter in one
[`PageParameters`](../site/src/lib/article/parameters.svelte.ts), which its
prose values and its figures read. The values in the prose are spans the
Markdown renderer wrote; the page turns them into text that follows the
parameter, and the parameter's own spans into sliders.

[`site/src/routes/+layout.ts`](../site/src/routes/+layout.ts) enables
prerendering. The SvelteKit adapter produces a static site in `site/build`. The
deployment workflow in
[`.github/workflows/deploy.yml`](../.github/workflows/deploy.yml) generates the
catalog, builds the articles, then builds that directory for GitHub Pages.

[`layout.md`](layout.md) defines the folder map and site build boundary. `site/`
contains only the frontend and generated site inputs. Notebook source, data,
documentation, and build tooling remain outside it.
