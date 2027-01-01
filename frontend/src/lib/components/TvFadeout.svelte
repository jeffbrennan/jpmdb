<script lang="ts">
	import { reveal } from '$lib/actions/reveal';
	import ShowsDetail from '$lib/components/ShowsDetail.svelte';
	import SpreadBar from '$lib/components/SpreadBar.svelte';
	import { jpmdb } from '$lib/data';
	import { isShow, spread, watches, YEAR } from '$lib/stats';

	const years = jpmdb.yearly;
	const max = Math.max(...years.map((v) => v.tv_count));
	// Edge to edge on the screen, so each year is as wide a tap target as it can be
	const LEFT = 17;
	const step = (350 - LEFT * 2) / years.length;
	const h = (n: number) => (n / max) * 132;

	let open = $state<number | null>(null);

	const rows = [
		{ label: 'Shows', data: spread(watches.filter(isShow)) },
		{ label: 'Movies', data: spread(watches.filter((e) => e.format === 'Film')) }
	];
</script>

<p>Tap a year to see the shows.</p>
<div {@attach reveal}>
	<svg viewBox="0 0 350 330" class="chart" role="group" aria-label="Shows watched each year">
		<g class="antenna">
			<path d="M175 66L112 8M175 66L232 14" stroke="var(--corn)" stroke-width="5" stroke-linecap="round" />
			<circle cx="112" cy="8" r="7" fill="var(--pink)" />
			<circle cx="232" cy="14" r="7" fill="var(--pink)" />
		</g>
		<path d="M143 68a32 24 0 0 1 64 0Z" fill="var(--grape)" />
		<path d="M70 300l-14 28M280 300l14 28" stroke="var(--grape)" stroke-width="12" stroke-linecap="round" />
		<rect x="0" y="64" width="350" height="244" rx="34" fill="var(--pink)" />
		<rect x="10" y="76" width="330" height="200" rx="25" fill="var(--grape)" />
		<circle cx="292" cy="292" r="7" fill="var(--hot)" />
		<circle cx="314" cy="292" r="7" fill="var(--hot)" />
		<path d="M34 288h90M34 296h90" stroke="var(--hot)" stroke-width="3" stroke-linecap="round" />

		{#each years as v, i}
			<g
				class="year"
				transform="translate({LEFT + step * i},0)"
				role="button"
				tabindex="0"
				aria-haspopup="dialog"
				aria-label="{v.year}, {v.tv_count} shows"
				onclick={() => (open = v.year)}
				onkeydown={(e) => {
					if (e.key !== 'Enter' && e.key !== ' ') return;
					e.preventDefault();
					open = v.year;
				}}
			>
				<rect class="hit" y="80" width={step} height="192" rx="8" />
				<rect
					class={['bar', (v.year === YEAR) && 'now']}
					style:transition-delay="{700 + i * 70}ms"
					x="3"
					y={244 - h(v.tv_count)}
					width={step - 6}
					height={h(v.tv_count)}
					rx="4"
				/>
				<text class={['n', (v.year === YEAR) && 'strong']} x={step / 2} y={237 - h(v.tv_count)} text-anchor="middle">{v.tv_count}</text>
				<text class={['n', (v.year === YEAR) && 'strong']} x={step / 2} y="261" text-anchor="middle">’{String(v.year).slice(2)}</text>
			</g>
		{/each}

		<!-- Static that clears when the set switches on -->
		<filter id="static"><feTurbulence type="fractalNoise" baseFrequency="0.9 0.35" numOctaves="2" /><feColorMatrix type="saturate" values="0" /></filter>
		<clipPath id="screen"><rect x="10" y="76" width="330" height="200" rx="25" /></clipPath>
		<g clip-path="url(#screen)" class="static"><rect x="0" y="60" width="350" height="260" filter="url(#static)" /></g>
	</svg>

	<h3>How you rated them</h3>
	<ul>
		{#each rows as r, i}
			<li><span>{r.label} <small>{r.data.count}</small></span><SpreadBar data={r.data} delay={900 + i * 150} /></li>
		{/each}
	</ul>
	<div class="key"><span><i></i>Middle half of scores, with the average</span></div>
</div>

{#if open}
	<ShowsDetail year={open} onclose={() => (open = null)} />
{/if}

<style>
	p {
		margin-bottom: 1rem;
		color: var(--ink-muted);
	}
	.year {
		cursor: pointer;
		-webkit-tap-highlight-color: transparent;
	}
	.hit {
		fill: #fff;
		fill-opacity: 0;
	}
	.year:active .hit,
	.year:focus-visible .hit {
		fill-opacity: 0.16;
	}
	@media (hover: hover) {
		.year:hover .hit {
			fill-opacity: 0.16;
		}
	}
	.year:focus-visible {
		outline: none;
	}
	.year:focus-visible .hit {
		stroke: var(--butter);
		stroke-width: 2.5;
	}
	.static {
		pointer-events: none;
	}
	.antenna {
		transform-origin: 175px 66px;
		animation: wobble 5s ease-in-out infinite;
	}
	@keyframes wobble {
		0%, 70%, 100% { transform: none; }
		76% { transform: rotate(-5deg); }
		84% { transform: rotate(4deg); }
		92% { transform: rotate(-2deg); }
	}
	.bar {
		fill: #8f7cc9;
		transform: scaleY(0);
		transform-box: fill-box;
		transform-origin: bottom;
		transition: transform 700ms var(--ease);
	}
	.bar.now {
		fill: var(--butter);
	}
	:global(.is-visible) .bar {
		transform: none;
	}
	.n {
		fill: #cfc2ff;
	}
	.n.strong {
		fill: var(--butter);
	}
	:global(.is-visible) .static {
		animation: tune 1000ms steps(7) forwards;
	}
	@keyframes tune {
		0% { opacity: 1; transform: none; }
		20% { transform: translateX(12px); }
		40% { transform: translateX(-16px); opacity: 0.9; }
		60% { transform: translateX(8px); }
		100% { opacity: 0; visibility: hidden; }
	}
	h3 {
		margin-block: 2.25rem 0.75rem;
		font-size: 1.15rem;
	}
	li {
		display: grid;
		grid-template-columns: 6.2rem 1fr;
		align-items: center;
		padding-block: 0.35rem;
		font-weight: 700;
		--bar: #5fb394;
	}
	small {
		font-weight: 400;
		color: var(--ink-muted);
	}
	.key {
		margin-top: 0.7rem;
	}
	.key i {
		width: 1.5rem;
		height: 0.8rem;
		border-radius: 9px;
		background: #5fb394;
	}
</style>
