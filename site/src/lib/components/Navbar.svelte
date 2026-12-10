<script lang="ts">
	import { resolve } from '$app/paths';
	import type { Snippet } from 'svelte';

	import Mark from '#lib/components/Mark.svelte';

	let {
		title,
		section,
		children
	}: { title: string; section?: { title: string; href: string }; children?: Snippet } = $props();
</script>

<header class="topbar">
	<div class="topbar__inner" class:topbar__inner--wrap={!section}>
		{#if section}
			<p class="topbar__trail">
				<a class="topbar__brand" href={resolve('/')} aria-label={title}>
					<Mark />
					<span class="topbar__name">{title}</span>
				</a>
				<a class="topbar__section" href={section.href}>{section.title}</a>
			</p>
		{:else}
			<h1 class="topbar__trail">
				<a class="topbar__brand" href={resolve('/')} aria-label={title}>
					<Mark />
					<span class="topbar__name">{title}</span>
				</a>
			</h1>
		{/if}
		{#if children}
			<div class="topbar__controls">{@render children()}</div>
		{/if}
	</div>
</header>

<style>
	.topbar {
		position: sticky;
		top: 0;
		z-index: var(--z-topbar);
		background: var(--surface);
		border-bottom: 1px solid var(--line);
	}
	.topbar__inner {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--space-3) var(--space-6);
		min-height: var(--navbar-height);
		max-width: var(--layout-width);
		margin: 0 auto;
		padding: var(--space-3) var(--gutter);
	}
	.topbar__trail {
		display: flex;
		align-items: center;
		gap: var(--space-3);
		min-width: 0;
		margin: 0;
		font-size: var(--text-base);
		font-weight: var(--font-weight-regular);
		line-height: 1.5;
	}
	.topbar__brand {
		display: inline-flex;
		flex-shrink: 0;
		align-items: center;
		min-width: 2rem;
		min-height: 2rem;
		gap: var(--space-2);
		font-size: var(--text-base);
		font-weight: var(--font-weight-strong);
		color: var(--content);
	}
	/* The section shares the brand's size and family and differs only in
	   weight and colour, so the bar reads as one line of the same type. */
	.topbar__section {
		display: inline-flex;
		align-items: center;
		min-height: 2rem;
		overflow: hidden;
		padding-left: var(--space-3);
		border-left: 1px solid var(--line);
		font-size: var(--text-base);
		line-height: 1.5;
		color: var(--content-secondary);
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	@media (hover: hover) and (pointer: fine) {
		.topbar__brand:hover .topbar__name,
		.topbar__section:hover {
			color: var(--content);
			text-decoration: underline;
		}
	}
	.topbar__controls {
		flex: 0 1 auto;
		margin-left: auto;
		display: flex;
		min-width: 0;
	}

	/* The home page's search and filters take their own row on a phone. */
	@media (max-width: 640px) {
		:global(:root:has(.topbar__inner--wrap)) {
			--navbar-height: 6.75rem;
		}
		.topbar__inner--wrap .topbar__controls {
			flex-basis: 100%;
			margin-left: 0;
		}
		.topbar__inner:not(.topbar__inner--wrap) {
			flex-wrap: nowrap;
		}
		.topbar__inner:not(.topbar__inner--wrap) .topbar__controls {
			flex-shrink: 0;
		}
		/* On an article the mark alone links home, leaving the row to the section. */
		.topbar__inner:not(.topbar__inner--wrap) .topbar__brand {
			justify-content: center;
		}
		.topbar__inner:not(.topbar__inner--wrap) .topbar__name {
			display: none;
		}
	}
</style>
