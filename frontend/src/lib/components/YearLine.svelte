<script lang="ts">
	import { fmtRating, jpmdb } from '$lib/data';
	import { mean, YEAR } from '$lib/stats';
	import type { WatchEntry } from '$lib/types';

	/** Average score per year. Years with fewer than three watches are left out. */
	let { entries }: { entries: WatchEntry[] } = $props();

	const points = $derived(
		jpmdb.meta.years.flatMap((year, i) => {
			const r = entries.filter((e) => e.watched_year === year).map((e) => e.rating);
			return r.length >= 3 ? [{ year, x: 14 + i * 32, avg: mean(r) }] : [];
		})
	);
	const hi = $derived(Math.max(...points.map((p) => p.avg)));
	const lo = $derived(Math.min(...points.map((p) => p.avg)));
	const y = $derived((r: number) => 26 + ((hi - r) / Math.max(1, hi - lo)) * 54);
</script>

<svg viewBox="0 0 350 124" class="chart" role="img" aria-label={points.map((p) => `${p.year}: ${fmtRating(p.avg)}`).join(', ')}>
	<path pathLength="1" d={points.map((p, i) => `${i ? 'L' : 'M'}${p.x} ${y(p.avg)}`).join('')} />
	{#each points as p}
		{const now = $derived(p.year === YEAR)}
		<circle cx={p.x} cy={y(p.avg)} r={now ? 7 : 4} class={[now && 'now']} />
		<text x={p.x} y={y(p.avg) - 12} text-anchor="middle" class={[now && 'strong']}>{fmtRating(p.avg)}</text>
		<text x={p.x} y="118" text-anchor="middle" class={[now && 'strong']}>’{String(p.year).slice(2)}</text>
	{/each}
</svg>

<style>
	path {
		fill: none;
		stroke: var(--line);
		stroke-width: 2.5;
		stroke-dasharray: 1;
		stroke-dashoffset: 1;
		transition: stroke-dashoffset 1500ms 500ms ease-in-out;
	}
	:global(.is-visible) path {
		stroke-dashoffset: 0;
	}
	circle {
		fill: var(--line);
	}
	.now {
		fill: var(--now);
	}
</style>
