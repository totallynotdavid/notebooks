<script lang="ts">
	import type { Site, Topic } from '#lib/catalog.generated.js';

	let { site, topics }: { site: Site; topics: Topic[] } = $props();
</script>

<footer class="footer">
	<div class="footer__inner">
		<nav class="footer__column" aria-label="Topics">
			<h2 class="footer__heading">Topics</h2>
			<ul>
				{#each topics as topic (topic.id)}
					<li><a href="?topic={topic.id}">{topic.title}</a></li>
				{/each}
			</ul>
		</nav>

		<nav class="footer__column" aria-label="Project">
			<h2 class="footer__heading">Project</h2>
			<ul>
				<li><a href={site.repository} rel="external noopener">Code on GitHub ↗</a></li>
				<li><a href="{site.repository}/issues" rel="external noopener">Report a problem ↗</a></li>
				<li><a href="{site.repository}/blob/HEAD/LICENSE" rel="external noopener">MIT licence ↗</a></li>
			</ul>
		</nav>
	</div>
</footer>

<style>
	.footer {
		padding: var(--space-12) 0 calc(var(--space-12) + env(safe-area-inset-bottom));
		background: var(--deemphasized);
		border-top: 1px solid var(--line);
		color: var(--content-secondary);
		font: var(--font-weight-regular) var(--text-sm) / 1.5 var(--font-base);
	}
	.footer__inner {
		display: grid;
		grid-template-columns: minmax(0, 1fr);
		gap: var(--space-8) var(--space-12);
		max-width: var(--layout-width);
		margin: 0 auto;
		padding: 0 var(--gutter);
	}
	.footer__heading {
		margin: 0 0 var(--space-2);
		color: var(--content-secondary);
		font: var(--font-weight-regular) var(--text-xs) / 1.4 var(--font-mono);
		letter-spacing: 0.06em;
		text-transform: uppercase;
	}
	.footer__column ul {
		display: grid;
		gap: 0;
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.footer__column a {
		display: inline-flex;
		align-items: center;
		min-height: 1.75rem;
		padding-block: var(--space-1);
		color: var(--content);
		transition: color var(--duration-fast) var(--ease-out);
	}
	@media (hover: hover) and (pointer: fine) {
		.footer__column a:hover {
			color: var(--accent);
		}
	}

	@media (min-width: 768px) {
		.footer__inner {
			grid-template-columns: minmax(0, 1.4fr) minmax(0, 1fr);
		}
	}

	@media (prefers-reduced-motion: reduce) {
		.footer__column a {
			transition: none;
		}
	}
</style>
