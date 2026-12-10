<script lang="ts">
	import { getParameters } from '#lib/article/parameters.svelte.js';
	import { readPalette, renderPlot } from '#lib/article/plot.js';
	import type { PlotSpec } from '#lib/article/types.js';
	import { attachZoom, type Zoom } from '#lib/article/zoom.js';

	import Player from './Player.svelte';

	// A grid that shares one player passes `frame` in and turns `player` off.
	let {
		spec,
		frame = $bindable(0),
		player = true
	}: { spec: PlotSpec; frame?: number; player?: boolean } = $props();

	const page = getParameters();
	// A figure bound to a page parameter shows that parameter's value.
	const parameter = $derived(spec.frames?.parameter);
	const shown = $derived(parameter === undefined ? frame : page.current[parameter]);
	const reference = $derived(parameter === undefined ? undefined : (page.held[parameter] ?? undefined));

	let width = $state(0);
	let canvas: HTMLDivElement | undefined = $state();

	// A figure's own width is a maximum; it still shrinks with the column.
	const plotWidth = $derived(
		typeof spec.options.width === 'number' ? Math.min(width, spec.options.width) : width
	);
	// Room for the plot before it draws on the client, so the page does not shift.
	const reserved = $derived(
		typeof spec.options.height === 'number' ? spec.options.height : spec.options.aspectRatio ? 0 : 400
	);

	let zoom: Zoom = $state({});
	const zoomedIn = $derived(zoom.x !== undefined || zoom.y !== undefined);

	$effect(() => {
		if (!canvas || width === 0) return;
		const chart = renderPlot(spec, shown, plotWidth, readPalette(canvas), zoom, reference);
		canvas.replaceChildren(chart);
		return attachZoom(chart, (next) => (zoom = { ...zoom, ...next }));
	});
</script>

<div class="plot" bind:clientWidth={width}>
	{#if zoomedIn}
		<button type="button" class="plot__reset" onclick={() => (zoom = {})}>Reset zoom</button>
	{/if}
	<!-- svelte-ignore a11y_no_static_element_interactions -->
	<div
		class="plot__canvas"
		bind:this={canvas}
		style:min-height="{reserved}px"
		ondblclick={() => (zoom = {})}
	></div>
	{#if spec.frames && player}
		<Player frames={spec.frames} bind:frame maxWidth={plotWidth} />
	{/if}
</div>

<style>
	.plot {
		position: relative;
		min-width: 0;
	}
	.plot__reset {
		position: absolute;
		top: 0;
		right: 0;
		z-index: 1;
		min-height: 2rem;
		padding: var(--space-1) var(--space-2);
		background: var(--page);
		border: 1px solid var(--content-secondary);
		border-radius: var(--radius-sm);
		color: var(--content);
		font: var(--font-weight-regular) var(--text-sm) var(--font-mono);
		cursor: pointer;
		transition:
			background-color var(--duration-fast) var(--ease-out),
			transform var(--duration-fast) var(--ease-out);
	}
	@media (hover: hover) and (pointer: fine) {
		.plot__reset:hover {
			background: var(--code-bg);
		}
	}
	.plot__reset:active {
		transform: scale(0.97);
	}
	.plot__reset:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
	}
	.plot__canvas :global(figure) {
		width: fit-content;
		max-width: 100%;
		margin: 0 auto;
	}
	.plot__canvas :global(h2) {
		margin: 0 0 var(--space-3);
		font-size: var(--text-base);
		line-height: 1.4;
		text-wrap: balance;
	}
	/* Plot's stylesheet sets the tip fill to white on the svg itself. */
	.plot__canvas :global(svg) {
		display: block;
		--plot-background: var(--page);
	}
	/* A chart with no title or legend is a bare svg, narrower than the column. */
	.plot__canvas > :global(svg) {
		margin: 0 auto;
	}
	/* Plot styles its legend apart from the chart, in a system font. */
	.plot__canvas :global([class*='-swatches']) {
		font-family: var(--font-mono);
		font-size: var(--text-xs);
	}

	@media (prefers-reduced-motion: reduce) {
		.plot__reset {
			transition: none;
		}
		.plot__reset:active {
			transform: none;
		}
	}
</style>
