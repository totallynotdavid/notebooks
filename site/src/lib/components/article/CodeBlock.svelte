<script lang="ts">
	let { html }: { html: string } = $props();
</script>

<!-- Highlighted at build time by Shiki. -->
<div class="code">{@html html}</div>

<style>
	.code {
		margin: var(--space-2) 0 var(--space-4);
	}
	/* Code shows only when the reader turns it on; see lib/article/code.ts. */
	:global(html:not([data-code])) .code {
		display: none;
	}
	.code :global(pre) {
		overflow-x: auto;
		margin: 0;
		padding: var(--space-3) var(--space-4);
		background: var(--code-bg);
		border-radius: var(--radius-sm);
		font: var(--font-weight-regular) var(--text-sm) / 1.55 var(--font-mono);
	}
	.code :global(.shiki span) {
		color: var(--shiki-light);
	}
	@media (prefers-color-scheme: dark) {
		.code :global(.shiki span) {
			color: var(--shiki-dark);
		}
	}
</style>
