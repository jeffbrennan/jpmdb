<script lang="ts">
	import { reveal } from '$lib/actions/reveal';
	import { fmtRating, jpmdb } from '$lib/data';
	import { YEAR } from '$lib/stats';

	const W = 350;
	const H = 330;
	const L = 20;
	const years = jpmdb.yearly;
	const step = (W - L) / years.length;
	const x = (i: number) => L + step * (i + 0.5);
	const y = (r: number) => 20 + ((9.2 - r) / 4.4) * 272;
	const line = years.map((v, i) => `${i ? 'L' : 'M'}${x(i)} ${y(v.mean)}`).join('');

	let picked = $state(years.length - 1);
	const active = $derived(years[picked]);

	function pick(ev: PointerEvent | MouseEvent) {
		const box = (ev.currentTarget as SVGElement).getBoundingClientRect();
		const px = ((ev.clientX - box.left) / box.width) * W;
		picked = Math.max(0, Math.min(years.length - 1, Math.floor((px - L) / step)));
	}
</script>

<div {@attach reveal}>
	<div class="readout">
		<span>{active.year}<small>Half your scores were between {fmtRating(active.p25)} and {fmtRating(active.p75)}</small></span>
		<b>{fmtRating(active.mean, 2)}</b>
	</div>
	<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
	<svg
		viewBox="0 0 {W} {H}"
		class="chart"
		role="img"
		aria-label="Average score each year: {years.map((v) => `${v.year}, ${fmtRating(v.mean, 2)}`).join('; ')}"
		onclick={pick}
		onpointermove={pick}
	>
		{#each [5, 6, 7, 8, 9] as t}
			<line x1={L} x2={W} y1={y(t)} y2={y(t)} stroke="var(--rule)" />
			<text x={L - 7} y={y(t) + 4} text-anchor="end">{t}</text>
		{/each}
		{#each years as v, i}
			<rect
				class={['bar', (v.year === YEAR) && 'now', (picked === i) && 'picked']}
				style:transition-delay="{i * 60}ms"
				x={x(i) - 10}
				y={y(v.p75)}
				width="20"
				height={y(v.p25) - y(v.p75)}
				rx="10"
			/>
		{/each}
		<path d={line} class="avg" pathLength="1" />
		{#each years as v, i}
			<circle
				class="dot"
				style:transition-delay="{600 + i * 60}ms"
				cx={x(i)}
				cy={y(v.mean)}
				r={v.year === YEAR ? 7 : 5}
				fill={v.year === YEAR ? 'var(--butter)' : 'var(--corn)'}
			/>
			<text class={[(picked === i) && 'strong']} x={x(i)} y={H - 6} text-anchor="middle">’{String(v.year).slice(2)}</text>
		{/each}
	</svg>
	<div class="key">
		<span><i class="k-bar"></i>Middle half of scores</span>
		<span><i class="k-dot"></i>Average</span>
	</div>
</div>

<style>
	.chart {
		margin-block: 0.5rem 0.75rem;
		cursor: pointer;
	}
	.bar {
		fill: #f2679f;
		transform: scaleY(0);
		transform-box: fill-box;
		transform-origin: bottom;
		transition: transform 800ms var(--spring);
	}
	.bar.picked {
		fill: var(--hot);
	}
	.bar.now {
		fill: var(--grape);
	}
	:global(.is-visible) .bar {
		transform: none;
	}
	.avg {
		fill: none;
		stroke: var(--grape);
		stroke-width: 2;
		stroke-dasharray: 1;
		stroke-dashoffset: 1;
		transition: stroke-dashoffset 1200ms 500ms ease-in-out;
	}
	:global(.is-visible) .avg {
		stroke-dashoffset: 0;
	}
	.dot {
		stroke: var(--grape);
		stroke-width: 2;
		transform: scale(0);
		transform-box: fill-box;
		transform-origin: center;
		transition: transform 400ms var(--spring);
	}
	:global(.is-visible) .dot {
		transform: none;
	}
	.k-bar {
		width: 1.5rem;
		height: 0.8rem;
		border-radius: 9px;
		background: #f2679f;
	}
	.k-dot {
		width: 0.75rem;
		height: 0.75rem;
		border-radius: 50%;
		background: var(--corn);
		border: 2px solid var(--grape);
	}
</style>
