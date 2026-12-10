<script lang="ts">
	import { onMount } from 'svelte';

	import { codeShown, showCode } from '#lib/article/code.js';

	let shown = $state(false);

	onMount(() => {
		shown = codeShown();
	});

	function toggle() {
		shown = !shown;
		showCode(shown);
	}
</script>

<button type="button" class="toggle" class:toggle--on={shown} onclick={toggle}>
	<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M5.5 4 1.5 8l4 4M10.5 4l4 4-4 4" /></svg>
	<span class="toggle__label">{shown ? 'Hide code' : 'Show code'}</span>
</button>

<style>
	.toggle {
		display: inline-flex;
		align-items: center;
		justify-content: center;
		min-width: 2rem;
		min-height: 2rem;
		gap: var(--space-2);
		padding: var(--space-1) var(--space-3);
		background: transparent;
		border: 1px solid var(--line);
		border-radius: var(--radius-sm);
		color: var(--content);
		font: var(--font-weight-regular) var(--text-sm) var(--font-mono);
		white-space: nowrap;
		cursor: pointer;
		transition:
			background-color var(--duration-fast) var(--ease-out),
			border-color var(--duration-fast) var(--ease-out),
			transform var(--duration-fast) var(--ease-out);
	}
	@media (hover: hover) and (pointer: fine) {
		.toggle:hover {
			background: var(--code-bg);
			border-color: var(--line-hover);
		}
	}
	.toggle--on {
		background: var(--code-bg);
		border-color: var(--accent-border);
	}
	.toggle:active {
		transform: scale(0.97);
	}
	.toggle:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
	}
	/* A phone keeps the header's width for the topic name; the label stays for screen readers. */
	@media (max-width: 640px) {
		.toggle {
			padding: var(--space-2);
		}
		.toggle__label {
			position: absolute;
			width: 1px;
			height: 1px;
			overflow: hidden;
			clip: rect(0, 0, 0, 0);
			white-space: nowrap;
		}
	}
	svg {
		width: 1rem;
		height: 1rem;
		fill: none;
		stroke: currentColor;
		stroke-width: 1.5;
		stroke-linecap: round;
		stroke-linejoin: round;
	}

	@media (prefers-reduced-motion: reduce) {
		.toggle {
			transition: none;
		}
		.toggle:active {
			transform: none;
		}
	}
</style>
