<script lang="ts">
	import { reveal } from '$lib/actions/reveal';
	import { fmtRating, jpmdb } from '$lib/data';
	import { detail } from '$lib/detail.svelte';
	import { watches } from '$lib/stats';

	const W = 350;
	const H = 270;
	const L = 20;
	const R = 54;
	const years = jpmdb.yearly.map((v) => ({
		year: v.year,
		old: v.nostalgia_mean ?? 0,
		fresh: v.new_mean ?? 0
	}));
	const x = (i: number) => L + 8 + (i / (years.length - 1)) * (W - L - R - 8);
	const y = (r: number) => 14 + ((8.2 - r) / 4) * 222;
	const path = (k: 'old' | 'fresh') =>
		years.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v[k]).toFixed(1)}`).join('');
	const last = years.length - 1;

	const tapes = watches
		.filter((e) => e.age_bucket === 'Nostalgia')
		.sort((a, b) => b.rating - a.rating)
		.slice(0, 6);
	const spines = ['#c2185b', '#3b50f5', '#0e5a46', '#21103d', '#c2185b', '#3b50f5'];
</script>

<div {@attach reveal}>
	<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Average score by year for titles over 15 years old and new releases. {years.map((v) => `${v.year}: old ${fmtRating(v.old)}, new ${fmtRating(v.fresh)}`).join('; ')}">
		{#each [5, 6, 7, 8] as t}
			<line x1={L} x2={W - R + 6} y1={y(t)} y2={y(t)} stroke="var(--rule)" />
			<text x={L - 7} y={y(t) + 4} text-anchor="end">{t}</text>
		{/each}
		<!-- The winning gap -->
		<path
			class="gap"
			d="M{x(last - 1)} {y(years[last - 1].old)}L{x(last)} {y(years[last].old)}V{y(years[last].fresh)}L{x(last - 1)} {y(years[last - 1].fresh)}Z"
		/>
		<path d={path('fresh')} pathLength="1" class="line" stroke="var(--grape)" />
		<path d={path('old')} pathLength="1" class="line" stroke="var(--hot)" />
		{#each [{ k: 'old' as const, c: 'var(--hot)', label: 'Old' }, { k: 'fresh' as const, c: 'var(--grape)', label: 'New' }] as s}
			{#each years as v, i}
				<circle cx={x(i)} cy={y(v[s.k])} r={i === last ? 6.5 : 3.5} fill={s.c} />
			{/each}
			<text class="big" x={x(last) + 12} y={y(years[last][s.k]) + 2}>{fmtRating(years[last][s.k])}</text>
			<text class="strong" x={x(last) + 12} y={y(years[last][s.k]) + 16}>{s.label}</text>
		{/each}
		{#each years as v, i}
			{#if i % 2 === 0}<text x={x(i)} y={H - 4} text-anchor="middle">{v.year}</text>{/if}
		{/each}
	</svg>
	<p class="note">Old is 16+ years, new is a year or less.</p>
</div>

<h3>Your favorite older movies</h3>
<ol {@attach reveal}>
	{#each tapes as t, i}
		<li style:--spine={spines[i]} style:transition-delay="{i * 90}ms">
			<button onclick={() => (detail.entry = t)}>
				<span class="yr">{t.start_year}</span>
				<span class="label">{t.title}</span>
				<b>{fmtRating(t.rating)}</b>
			</button>
		</li>
	{/each}
</ol>

<style>
	.line {
		fill: none;
		stroke-width: 3.5;
		stroke-linejoin: round;
		stroke-dasharray: 1;
		stroke-dashoffset: 1;
		transition: stroke-dashoffset 1500ms ease-in-out;
	}
	:global(.is-visible) .line {
		stroke-dashoffset: 0;
	}
	.gap {
		fill: var(--butter);
		opacity: 0;
		transition: opacity 500ms 1400ms;
	}
	:global(.is-visible) .gap {
		opacity: 1;
	}
	.note {
		margin-top: 0.75rem;
		font-size: 0.9rem;
		color: var(--ink-muted);
	}
	/* A stack of tapes, slightly misaligned */
	h3 {
		margin: 2.25rem 0 0.8rem;
		font-size: 1.15rem;
	}
	ol {
		margin: 0;
	}
	li {
		transform: translateX(-110vw);
		transition: transform 800ms var(--ease);
	}
	ol:global(.is-visible) li {
		transform: none;
	}
	ol:global(.is-visible) li:nth-child(even) {
		transform: translateX(8px);
	}
	ol:global(.is-visible) li:nth-child(3n) {
		transform: translateX(-5px);
	}
	button {
		display: grid;
		width: 100%;
		text-align: left;
		grid-template-columns: 3.4rem 1fr 3rem;
		align-items: center;
		min-height: 3.1rem;
		margin-bottom: 3px;
		padding: 0.35rem 0.5rem;
		border-radius: 5px;
		background: var(--spine);
		color: var(--corn);
		text-decoration: none;
		line-height: 1.1;
	}
	.label {
		background: var(--corn);
		color: var(--grape);
		font-weight: 700;
		min-height: 2.3rem;
		display: flex;
		align-items: center;
		padding: 0.2rem 0.7rem;
		border-radius: 2px;
	}
	.yr {
		font-weight: 700;
	}
	b {
		text-align: right;
		font-family: var(--display);
		font-weight: 400;
		font-size: 1.35rem;
	}
</style>
