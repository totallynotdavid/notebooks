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
		{#each topic.notebooks as notebook (notebook.slug)}
			<NotebookCard {notebook} />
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
		gap: 0.35rem;
		padding-bottom: 0.6rem;
		border-bottom: 2px solid var(--content);
		margin-bottom: 1.75rem;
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
		display: flex;
		flex-wrap: wrap;
		gap: 1.25rem;
	}
</style>
