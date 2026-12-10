<script lang="ts">
	import { getParameters } from '#lib/article/parameters.svelte.js';
	import type { Frames } from '#lib/article/types.js';

	let {
		frames,
		frame = $bindable(0),
		maxWidth
	}: { frames: Frames; frame?: number; maxWidth?: number } = $props();

	const scrubberId = $props.id();
	const page = getParameters();
	const labels = $derived(frames.labels);
	// A parameter slider picks one precomputed run; it has nothing to play.
	const parameter = $derived(frames.parameter);
	const name = $derived(parameter === undefined ? undefined : page.specs[parameter].name);
	const position = $derived(parameter === undefined ? frame : page.current[parameter]);

	function moveTo(index: number) {
		if (parameter === undefined) frame = index;
		else page.set(parameter, index);
	}
	let playing = $state(false);
	let touched = false;
	let root: HTMLDivElement | undefined = $state();
	const last = $derived(labels.length - 1);

	// Plays once, the first time most of the figure is on screen, unless the
	// reader asked for less motion or already moved the player.
	$effect(() => {
		const figure = root?.parentElement;
		if (!figure || parameter !== undefined) return;
		if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
		const observer = new IntersectionObserver(
			([entry]) => {
				// A figure taller than the screen counts once it fills most of it.
				const screen = entry.rootBounds?.height ?? innerHeight;
				const seen =
					entry.intersectionRatio >= 0.6 || entry.intersectionRect.height >= 0.6 * screen;
				if (!seen) return;
				observer.disconnect();
				if (!touched) playing = true;
			},
			{ threshold: [0, 0.2, 0.4, 0.6, 0.8, 1] }
		);
		observer.observe(figure);
		return () => observer.disconnect();
	});

	$effect(() => {
		if (!playing) return;
		const step = 1000 / frames.fps;
		let previous = performance.now();
		let request = requestAnimationFrame(function tick(now) {
			if (now - previous >= step) {
				previous = now;
				if (frame >= last) {
					playing = false;
					return;
				}
				frame += 1;
			}
			request = requestAnimationFrame(tick);
		});
		return () => cancelAnimationFrame(request);
	});

	function toggle() {
		touched = true;
		if (!playing && frame >= last) frame = 0;
		playing = !playing;
	}
</script>

<div class="player" bind:this={root} style:max-width={maxWidth ? `${maxWidth}px` : null}>
	{#if parameter !== undefined}
		<label class="player__name" for={scrubberId}>{name}</label>
	{:else}
		<button type="button" class="player__toggle" onclick={toggle} aria-label={playing ? 'Pause' : 'Play'}>
			{#if playing}
				<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 3h3v10H4zM9 3h3v10H9z" /></svg>
			{:else}
				<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2.5v11l9-5.5z" /></svg>
			{/if}
		</button>
		<label class="sr-only" for={scrubberId}>Frame</label>
	{/if}
	<input
		id={scrubberId}
		class="player__scrubber"
		type="range"
		min="0"
		max={last}
		bind:value={() => position, moveTo}
		oninput={() => {
			touched = true;
			playing = false;
		}}
		onpointerdown={() => parameter !== undefined && page.hold(parameter)}
		onpointerup={() => parameter !== undefined && page.release(parameter)}
		onpointercancel={() => parameter !== undefined && page.release(parameter)}
		aria-valuetext={labels[position]}
	/>
	<output class="player__label">{labels[position]}</output>
</div>

<style>
	.player {
		display: flex;
		align-items: center;
		gap: var(--space-3);
		margin: var(--space-3) auto 0;
		font-family: var(--font-mono);
		font-size: var(--text-sm);
	}
	.player__toggle {
		display: grid;
		place-items: center;
		flex-shrink: 0;
		width: 2.25rem;
		height: 2.25rem;
		padding: 0;
		background: transparent;
		border: 1px solid var(--content);
		border-radius: var(--radius-sm);
		color: var(--content);
		cursor: pointer;
		transition:
			background-color var(--duration-fast) var(--ease-out),
			color var(--duration-fast) var(--ease-out),
			transform var(--duration-fast) var(--ease-out);
	}
	@media (hover: hover) and (pointer: fine) {
		.player__toggle:hover {
			background: var(--content);
			color: var(--page);
		}
	}
	.player__toggle:active {
		transform: scale(0.96);
	}
	.player__toggle:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
	}
	.player__toggle svg {
		width: 1rem;
		height: 1rem;
		fill: currentColor;
	}
	.player__name {
		flex-shrink: 0;
		color: var(--content);
	}
	.player__scrubber {
		flex: 1;
		min-width: 0;
		min-height: 2rem;
		font-size: var(--text-base);
		accent-color: var(--accent);
	}
	.player__label {
		min-width: 9ch;
		color: var(--content-secondary);
		font-variant-numeric: tabular-nums;
		text-align: right;
	}

	@media (pointer: coarse) {
		.player__scrubber {
			min-height: 2.75rem;
		}
	}

	@media (prefers-reduced-motion: reduce) {
		.player__toggle {
			transition: none;
		}
		.player__toggle:active {
			transform: none;
		}
	}
</style>
