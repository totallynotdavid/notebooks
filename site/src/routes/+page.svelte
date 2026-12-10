<script lang="ts">
	import { goto } from '$app/navigation';
	import { page } from '$app/state';
	import { onMount } from 'svelte';

	import Controls from '#lib/components/Controls.svelte';
	import Footer from '#lib/components/Footer.svelte';
	import Navbar from '#lib/components/Navbar.svelte';
	import TopicGroup from '#lib/components/TopicGroup.svelte';
	import { site, topics } from '#lib/catalog.generated.js';
	import {
		applyFilters,
		EMPTY_FILTERS,
		filtersToSearchParams,
		parseFilters,
		type Filters
	} from '#lib/filters.js';

	// Read URL filters only after hydration so the prerendered HTML still matches.
	let mounted = $state(false);

	onMount(() => {
		mounted = true;
	});

	const filters = $derived(
		mounted ? parseFilters(new URLSearchParams(page.url.search)) : EMPTY_FILTERS
	);
	const filtered = $derived(applyFilters(topics, filters));

	function update(next: Filters) {
		const query = filtersToSearchParams(next).toString();

		goto(query ? `?${query}` : location.pathname, {
			replace: true,
			reset: false
		});
	}

	function focusSearch(event: KeyboardEvent) {
		if (event.key !== '/') return;

		const target = event.target as HTMLElement | null;
		const tag = target?.tagName;

		if (
			tag === 'INPUT' ||
			tag === 'SELECT' ||
			tag === 'TEXTAREA' ||
			target?.isContentEditable
		) {
			return;
		}

		event.preventDefault();
		document.getElementById('nb-search')?.focus();
	}
</script>

<svelte:window onkeydown={focusSearch} />

<svelte:head>
	<title>{site.title}</title>
	<meta name="description" content={site.description} />
</svelte:head>

<div class="page">
	<Navbar title={site.title}>
		<Controls {filters} {topics} onchange={update} />
	</Navbar>

	<main class="main">
		<h1 class="page-title">{site.title}</h1>

		{#if filtered.length === 0}
			<div class="empty">
				<p class="empty__message">No article matches these filters.</p>
				<button
					class="empty__reset"
					type="button"
					onclick={() => update(EMPTY_FILTERS)}
				>
					Clear filters
				</button>
			</div>
		{:else}
			<div class="topics">
				{#each filtered as topic (topic.id)}
					<TopicGroup {topic} />
				{/each}
			</div>
		{/if}
	</main>

	<Footer {site} {topics} />
</div>

<style>
	/* The main column grows so a short, filtered list keeps the footer at the bottom. */
	.page {
		display: flex;
		flex-direction: column;
		min-height: 100dvh;
	}

	.main {
		flex: 1 0 auto;
		width: 100%;
		max-width: var(--layout-width);
		margin: 0 auto;
		padding: var(--space-10) var(--gutter) var(--space-12);
	}

	.page-title {
		margin: 0 0 var(--space-10);
	}

	.topics {
		display: flex;
		flex-direction: column;
		gap: var(--space-12);
	}

	@media (max-width: 640px) {
		.main {
			padding-top: var(--space-8);
		}

		.page-title {
			margin-bottom: var(--space-8);
		}

		.topics {
			gap: var(--space-10);
		}
	}

	.empty {
		padding: var(--space-16) var(--space-4);
		text-align: center;
	}

	.empty__message {
		margin: 0 0 var(--space-4) 0;
		font-family: var(--font-mono);
		color: var(--content-secondary);
	}

	.empty__reset {
		min-height: 2.5rem;
		padding: var(--space-2) var(--space-4);
		background: transparent;
		border: 1px solid var(--content);
		border-radius: var(--radius-sm);
		font: var(--font-weight-regular) var(--text-sm) var(--font-mono);
		color: var(--content);
		cursor: pointer;
		transition:
			background-color var(--duration-fast) var(--ease-out),
			color var(--duration-fast) var(--ease-out),
			transform var(--duration-fast) var(--ease-out);
	}

	@media (hover: hover) and (pointer: fine) {
		.empty__reset:hover {
			background: var(--content);
			color: var(--page);
		}
	}

	.empty__reset:active {
		transform: scale(0.97);
	}

	.empty__reset:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
	}

	@media (prefers-reduced-motion: reduce) {
		.empty__reset {
			transition: none;
		}
		.empty__reset:active {
			transform: none;
		}
	}
</style>
