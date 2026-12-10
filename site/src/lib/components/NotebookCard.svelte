<script lang="ts">
	import { resolve } from '$app/paths';
	import type { Notebook } from '#lib/catalog.generated.js';

	let { notebook, index }: { notebook: Notebook; index: number } = $props();

	const [topic, id] = $derived(notebook.slug.split('/'));
	const ordinal = $derived(String(index).padStart(2, '0'));
</script>

<a class="card" href={resolve('/[topic]/[id]', { topic, id })}>
	<span class="card__index" aria-hidden="true">{ordinal}</span>
	<h3 class="card__title">{notebook.title}</h3>
	<p class="card__summary">{notebook.summary}</p>
</a>

<style>
	.card {
		display: flex;
		min-width: 0;
		flex-direction: column;
		gap: var(--space-2);
		padding: var(--space-6);
		background: var(--surface-2);
		border: 1px solid var(--line);
		border-radius: var(--radius-md);
		color: var(--content);
		transition:
			background-color var(--duration-fast) var(--ease-out),
			border-color var(--duration-fast) var(--ease-out);
	}
	@media (hover: hover) and (pointer: fine) {
		.card:hover {
			background: var(--surface-hover);
			border-color: var(--accent-border);
			text-decoration: none;
		}
		.card:hover .card__title {
			color: var(--accent);
		}
	}
	.card:active {
		background: var(--surface-active);
		border-color: var(--accent);
	}
	.card:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
	}
	.card:visited {
		color: var(--content-secondary);
	}
	.card__index {
		font-family: var(--font-mono);
		font-size: var(--text-xs);
		line-height: 1.3;
		font-variant-numeric: tabular-nums;
		color: var(--content-secondary);
	}
	.card__title {
		margin: 0;
		font-size: var(--text-lg);
		font-weight: var(--font-weight-strong);
		line-height: 1.3;
		text-wrap: balance;
		transition: color var(--duration-fast) var(--ease-out);
	}
	.card__summary {
		margin: 0;
		line-height: 1.5;
		color: var(--content-secondary);
	}

	@media (prefers-reduced-motion: reduce) {
		.card,
		.card__title {
			transition: none;
		}
	}
</style>
