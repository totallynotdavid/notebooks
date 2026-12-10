# Design

Values live in [layout.css](../site/src/routes/layout.css). This document names
which token plays which role and the rules a check cannot measure. A rule is
added here when the same correction is made twice.

## Overview

An editorial physics notebook catalog and article reader: serif prose and
headings paired with monospace labels, numeric tables, and interactive plots on
plum-tinted neutral surfaces.

## Colors

| Role            | Token                   |
| --------------- | ----------------------- |
| Page            | `--page`                |
| Raised surface  | `--surface`             |
| Card surface    | `--surface-2`           |
| Hovered surface | `--surface-hover`       |
| Active surface  | `--surface-active`      |
| Code surface    | `--code-bg`             |
| Body text       | `--content`             |
| Secondary text  | `--content-secondary`   |
| Hairline line   | `--line`                |
| Field border    | `--field-border`        |
| Action          | `--accent`              |
| Action border   | `--accent-border`       |
| Series palette  | `--chart-1`–`--chart-6` |

## Typography

| Role                | Token          | Weight token            |
| ------------------- | -------------- | ----------------------- |
| Display title       | `--text-3xl`   | `--font-weight-strong`  |
| Narrow display      | `--text-2xl`   | `--font-weight-strong`  |
| Topic, section `h2` | `--text-xl`    | `--font-weight-strong`  |
| Card title, `h3`    | `--text-lg`    | `--font-weight-strong`  |
| Article body        | `--text-prose` | `--font-weight-regular` |
| UI body, inputs     | `--text-base`  | `--font-weight-regular` |
| Code, tables, meta  | `--text-sm`    | `--font-weight-regular` |
| Indices, ticks      | `--text-xs`    | `--font-weight-regular` |

## Layout

Spacing uses `--space-1` through `--space-16`, with `--gutter` framing
`--layout-width` on catalog pages and a centered reading column with wider
figure tracks on article pages.

## Elevation and Depth

The site stays flat. Cards and raised panels separate from `--page` using
`--surface-2`, hairline `--line` borders, and tinted `--surface-hover` and
`--accent-border` states instead of drop shadows.

## Shapes

| Element Kind         | Token         |
| -------------------- | ------------- |
| Inputs, code, toggle | `--radius-sm` |
| Cards, pager links   | `--radius-md` |
| Large containers     | `--radius-lg` |

## Motion

Interactive colour, border, and press transitions use `--duration-fast` with
`--ease-out`. Hover effects sit inside
`@media (hover: hover) and (pointer: fine)` and disable transitions under
`prefers-reduced-motion: reduce`.

## Components

Start a new screen from the one closest to it:

| Screen kind  | Start from                                  |
| ------------ | ------------------------------------------- |
| Catalog list | `site/src/routes/+page.svelte`              |
| Article view | `site/src/routes/[topic]/[id]/+page.svelte` |

| Need              | Use            | Instead of             |
| ----------------- | -------------- | ---------------------- |
| Section header    | `TopicGroup`   | Inline ad-hoc headings |
| Catalog entry     | `NotebookCard` | Plain unstyled links   |
| Scrubber / slider | `Player`       | Bare range inputs      |

## Do's and Don'ts

- Reserve `--accent` for interactive parameters, links, focus, and hover cues;
  formula term notes start at `--chart-2`.
- Keep all base element styling inside `@layer base` and article prose rules
  inside `@layer components`.
- Anchor KaTeX MathML inside `.katex` so hidden math elements never widen narrow
  viewports.
- Strip prohibited `aria-label` attributes from unroled Observable Plot `<g>`
  wrappers after rendering.
