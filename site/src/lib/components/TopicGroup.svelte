<script lang="ts">
	import NotebookCard from './NotebookCard.svelte';
	import type { Topic } from '#lib/catalog.generated.js';

	let { topic }: { topic: Topic } = $props();
</script>

<section class="topic" id={topic.id}>
	<div class="topic__head">
		<h2 class="topic__title">{topic.title}</h2>
		<p class="topic__summary">{topic.summary}</p>
	</div>

	<div class="cards">
		{#each topic.notebooks as notebook, i (notebook.slug)}
			<NotebookCard {notebook} index={i + 1} />
		{/each}
	</div>
</section>

<style>
	.topic {
		display: flex;
		flex-direction: column;
	}
	.topic__head {
		display: flex;
		flex-direction: column;
		gap: var(--space-2);
		padding-bottom: var(--space-4);
		border-bottom: 1px solid var(--line);
		margin-bottom: var(--space-6);
	}
	.topic__title {
		margin: 0;
	}
	.topic__summary {
		margin: 0;
		max-width: 60ch;
		color: var(--content-secondary);
	}
	.cards {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(min(100%, 19rem), 1fr));
		gap: var(--space-6);
	}
	@media (max-width: 640px) {
		.cards {
			gap: var(--space-4);
		}
	}
</style>
