<script lang="ts">
	import type { Topic } from '#lib/catalog.generated.js';
	import type { Filters } from '#lib/filters.js';

	let {
		filters,
		topics,
		onchange
	}: {
		filters: Filters;
		topics: Topic[];
		onchange: (next: Filters) => void;
	} = $props();
</script>

<form class="controls" role="search" onsubmit={(event) => event.preventDefault()}>
	<div class="controls__field controls__field--search">
		<label class="controls__label" for="nb-search">Search</label>
		<input
			id="nb-search"
			name="q"
			class="controls__input"
			type="search"
			value={filters.query}
			oninput={(event) => onchange({ ...filters, query: event.currentTarget.value })}
			placeholder="Lorenz, Ising, Monte Carlo..."
			autocomplete="off"
		/>
		<kbd class="controls__hint" aria-hidden="true">/</kbd>
	</div>
	<div class="controls__field">
		<label class="controls__label" for="nb-topic">Topic</label>
		<select
			id="nb-topic"
			name="topic"
			class="controls__input controls__select"
			value={filters.topicId}
			onchange={(event) => onchange({ ...filters, topicId: event.currentTarget.value })}
		>
			<option value="">All topics</option>
			{#each topics as topic (topic.id)}
				<option value={topic.id}>{topic.title}</option>
			{/each}
		</select>
	</div>
</form>

<style>
	.controls {
		display: flex;
		align-items: center;
		justify-content: flex-end;
		gap: var(--space-3);
	}
	.controls__field {
		display: flex;
		min-width: 0;
	}
	.controls__field--search {
		position: relative;
		flex: 0 1 18rem;
	}

	@media (max-width: 640px) {
		.controls {
			width: 100%;
		}
		.controls__field--search {
			flex: 1 1 auto;
		}
	}
	.controls__label {
		position: absolute;
		width: 1px;
		height: 1px;
		padding: 0;
		margin: -1px;
		overflow: hidden;
		clip: rect(0, 0, 0, 0);
		white-space: nowrap;
		border: 0;
	}
	.controls__input {
		width: 100%;
		min-height: 2.75rem;
		padding: var(--space-2) var(--space-3);
		background: var(--page);
		border: 1px solid var(--field-border);
		border-radius: var(--radius-sm);
		font: var(--font-weight-regular) var(--text-base) / 1.4 var(--font-base);
		color: var(--content);
		accent-color: var(--accent);
	}
	.controls__field--search .controls__input {
		padding-right: var(--space-8);
	}
	.controls__input::placeholder {
		color: var(--content-secondary);
	}
	.controls__input:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
		border-color: var(--accent);
	}
	.controls__select {
		max-width: 16rem;
		overflow: hidden;
		font-family: var(--font-mono);
		font-size: var(--text-base);
		text-overflow: ellipsis;
		white-space: nowrap;
		cursor: pointer;
	}
	@media (min-width: 1024px) {
		.controls__select {
			font-size: var(--text-sm);
		}
	}
	.controls__hint {
		position: absolute;
		top: 50%;
		right: var(--space-2);
		transform: translateY(-50%);
		padding: 0 var(--space-1);
		font: var(--font-weight-regular) var(--text-xs) / 1.4 var(--font-mono);
		color: var(--content-secondary);
		background: var(--page);
		border: 1px solid var(--field-border);
		border-radius: var(--radius-sm);
		pointer-events: none;
		transition: opacity var(--duration-fast) var(--ease-out);
	}
	.controls__input:focus + .controls__hint,
	.controls__input:not(:placeholder-shown) + .controls__hint {
		opacity: 0;
	}

	@media (prefers-reduced-motion: reduce) {
		.controls__hint {
			transition: none;
		}
	}
</style>
