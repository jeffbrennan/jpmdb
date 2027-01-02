<script lang="ts">
	import { reveal } from '$lib/actions/reveal';
	import YearLine from '$lib/components/YearLine.svelte';
	import { fmtRating, jpmdb } from '$lib/data';
	import { jitter, tier, watches } from '$lib/stats';

	const W = 350;
	const COL = 34;
	const ROW = 33;
	const LEFT = 5;

	const isHorror = (g: string[]) => g.includes('Horror');
	const stacks = new Array<number>(10).fill(0);
	const ghosts = watches
		.filter((e) => isHorror(e.genres))
		.sort((a, b) => a.rating - b.rating)
		.map((e, i) => {
			const col = Math.min(9, Math.floor(e.rating));
			return { e, i, col, row: stacks[col]++, kind: tier(e.rating) };
		});
	const BASE = Math.max(...stacks) * ROW + 14;
	const H = BASE + 26;

	let picked = $state<number | null>(null);
	const active = $derived(picked === null ? ghosts[0] : ghosts[picked]);

	function pick(ev: PointerEvent | MouseEvent) {
		const box = (ev.currentTarget as SVGElement).getBoundingClientRect();
		const col = Math.floor((((ev.clientX - box.left) / box.width) * W - LEFT) / COL);
		const row = Math.floor((BASE - ((ev.clientY - box.top) / box.height) * H) / ROW);
		const hit = ghosts.findIndex((g) => g.col === col && g.row === row);
		if (hit >= 0) picked = hit;
	}
</script>

<div class="horror" {@attach reveal}>
	<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
	<svg
		viewBox="0 0 {W} {H}"
		class="chart"
		role="img"
		aria-label="{ghosts.length} horror watches stacked by score"
		onclick={pick}
		onpointermove={(e) => e.pointerType === 'mouse' && pick(e)}
	>
		{#each ghosts as g}
			<g transform="translate({LEFT + COL * (g.col + 0.5)},{BASE - ROW * (g.row + 0.5)})">
				<g class="rise" style:animation-delay="{g.i * 28}ms">
					<g class={[`bob ${g.kind}`, (active === g) && 'picked']} style:animation-delay="-{(jitter(g.i) * 4).toFixed(2)}s">
						<path class="sheet" d="M-12 14V-2C-12-18 12-18 12-2V14L8 10 4 14 0 10-4 14-8 10Z" />
						{#if g.kind === 'burnt'}
							<path class="eyes" d="M-7-5l5 5m0-5l-5 5M2-5l5 5m0-5l-5 5" />
						{:else if g.kind === 'golden'}
							<path class="eyes" d="M-7-2q2.500-4 5 0M2-2q2.500-4 5 0M-4 3q4 5 8 0" />
						{:else}
							<ellipse cx="-4.500" cy="-2.500" rx="2" ry="3" class="eye" />
							<ellipse cx="4.500" cy="-2.500" rx="2" ry="3" class="eye" />
						{/if}
					</g>
				</g>
			</g>
		{/each}
		<line x1={LEFT} x2={LEFT + COL * 10} y1={BASE + 2} y2={BASE + 2} stroke="var(--ink-faint)" stroke-width="2" />
		{#each Array.from({ length: 11 }, (_, i) => i) as t}
			<text x={LEFT + COL * t} y={BASE + 20} text-anchor={t === 0 ? 'start' : t === 10 ? 'end' : 'middle'}>{t}</text>
		{/each}
	</svg>

	<div class="readout" aria-live="polite">
		<span><span class="title">{active.e.title}</span><small>{picked === null ? 'Tap a ghost to see the title' : `IMDb ${fmtRating(active.e.imdb)}`}</small></span>
		<b>{fmtRating(active.e.rating)}</b>
	</div>

	<h3>Average horror score by year</h3>
	<YearLine entries={jpmdb.entries.filter((e) => isHorror(e.genres))} />
</div>

<!-- Slime running into the next scene -->
<svg class="drip" viewBox="0 0 400 70" preserveAspectRatio="none" aria-hidden="true">
	<path
		d="M0 0H400V14C392 14 390 34 380 34S370 12 358 12 348 58 336 58 326 16 312 16 302 30 292 30 282 10 266 10 256 44 244 44 234 14 220 14 212 68 198 68 188 16 174 16 164 36 152 36 142 12 128 12 120 52 108 52 98 14 84 14 74 28 64 28 54 10 42 10 34 42 22 42 12 14 0 14Z"
	/>
</svg>

<style>
	.horror {
		--line: var(--lilac);
		--now: var(--pink);
	}
	.chart {
		cursor: pointer;
	}
	.rise {
		opacity: 0;
	}
	:global(.is-visible) .rise {
		animation: rise 700ms var(--spring) both;
	}
	@keyframes rise {
		from {
			opacity: 0;
			transform: translateY(50px) scale(0.4);
		}
		to {
			opacity: 1;
			transform: none;
		}
	}
	.bob {
		animation: bob 4s ease-in-out infinite;
	}
	@keyframes bob {
		50% {
			transform: translateY(-2.5px) rotate(3deg);
		}
	}
	.sheet {
		fill: var(--corn);
	}
	.golden .sheet {
		fill: var(--butter);
	}
	.burnt .sheet {
		fill: #6d55a3;
	}
	.picked .sheet {
		stroke: var(--pink);
		stroke-width: 3;
	}
	.eye {
		fill: var(--grape);
	}
	.eyes {
		fill: none;
		stroke: var(--grape);
		stroke-width: 2;
		stroke-linecap: round;
	}
	.burnt .eyes {
		stroke: var(--corn);
	}
	h3 {
		margin-top: 2rem;
		font-size: 1.05rem;
	}
	.drip {
		position: absolute;
		z-index: 2;
		left: 0;
		top: calc(100% - 1px);
		width: 100%;
		height: clamp(48px, 9vw, 90px);
		fill: var(--grape);
	}
</style>
