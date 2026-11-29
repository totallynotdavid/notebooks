<script lang="ts">
	import { resolve } from '$app/paths';
	import type { Notebook } from '#lib/catalog.generated.js';

	let { notebook }: { notebook: Notebook } = $props();

	const [topic, id] = $derived(notebook.slug.split('/'));
</script>

<a class="card" href={resolve('/[topic]/[id]', { topic, id })}>
	<h4 class="card__title">{notebook.title}</h4>
	<p class="card__summary">{notebook.summary}</p>
</a>

<style>
	.card {
		display: flex;
		flex: 1 1 17rem;
		min-width: 0;
		max-width: 22rem;
		flex-direction: column;
		gap: 0.5rem;
		padding: 1.35rem;
		background: var(--deemphasized);
		border: 2px solid var(--card-border);
		color: var(--content);
		transition:
			border-color 180ms ease-out,
			border-radius 180ms ease-out,
			box-shadow 180ms ease-out,
			transform 180ms ease-out;
	}
	.card:hover {
		border-color: var(--content);
		border-radius: 2px;
		box-shadow: 3px 3px 0 0 var(--content);
		transform: translate(-3px, -3px);
		text-decoration: none;
	}
	.card:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
	}
	.card:visited {
		color: var(--content-secondary);
	}
	.card__title {
		margin: 0;
		font-size: var(--text-title);
		font-weight: 700;
		line-height: 1.3;
		text-wrap: balance;
	}
	.card:hover .card__title {
		color: var(--accent);
	}
	.card__summary {
		margin: 0;
		line-height: 1.5;
		color: var(--content-secondary);
	}

	@media (prefers-reduced-motion: reduce) {
		.card {
			transition: border-color 150ms ease-out;
		}
		.card:hover {
			box-shadow: none;
			transform: none;
		}
	}
</style>
