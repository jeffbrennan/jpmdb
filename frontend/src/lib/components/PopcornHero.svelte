<script lang="ts">
	import Clapperboard from '$lib/components/Clapperboard.svelte';
	import Kernel from '$lib/components/Kernel.svelte';
	import { fmtRating } from '$lib/data';
	import { jitter, tier, watches, YEAR, type Tier } from '$lib/stats';

	const W = 350;
	const H = 420;
	const TOP = 12;
	const RIM = 232;
	/** Lowest row sits clear of the rim so no kernel is covered. */
	const FLOOR = RIM - 15;
	const TALL = 193;

	// Hex-pack a dome above the rim, tightening until every watch has a spot.
	function dome(n: number) {
		for (let s = 24; ; s -= 0.1) {
			const pts: { x: number; y: number; d: number }[] = [];
			for (let row = 0; row * s * 0.866 < TALL; row++) {
				const dy = row * s * 0.866;
				for (let x = -150 + (row % 2) * (s / 2); x <= 150; x += s) {
					const d = (x / 131) ** 2 + (dy / TALL) ** 2;
					if (d <= 1) pts.push({ x: W / 2 + x, y: FLOOR - dy, d });
				}
			}
			if (pts.length >= n) {
				return pts
					.sort((a, b) => a.d - b.d)
					.slice(0, n)
					.sort((a, b) => b.y - a.y);
			}
		}
	}

	const COL = 33;
	const LEFT = 10;
	const BASE = 384;
	const spots = dome(watches.length);
	const stacked = new Array<number>(10).fill(0);

	// Each kernel knows its place in the bucket and its place in the score chart.
	const kernels = watches.map((e, i) => {
		const col = Math.min(9, Math.floor(e.rating));
		const k = stacked[col]++;
		return {
			e,
			kind: tier(e.rating),
			turn: jitter(i) * 360,
			x: spots[i].x + (jitter(i + 500) - 0.5) * 3,
			y: spots[i].y + (jitter(i + 900) - 0.5) * 3,
			sx: LEFT + COL * (col + 0.5) + (k % 2 ? 7.5 : -7.5),
			sy: BASE - 8 - Math.floor(k / 2) * 14
		};
	});

	const counts = (['golden', 'popped', 'burnt'] as Tier[]).map((kind) => ({
		kind,
		n: kernels.filter((k) => k.kind === kind).length,
		label: { golden: '9 and up', popped: '5 to 8.9', burnt: 'Under 5' }[kind]
	}));

	let take = $state(0);
	let sorted = $state(false);
	let picked = $state<number | null>(null);
	let svg: SVGSVGElement;

	function pick(ev: PointerEvent | MouseEvent) {
		const box = svg.getBoundingClientRect();
		const px = ((ev.clientX - box.left) / box.width) * W;
		const py = TOP + ((ev.clientY - box.top) / box.height) * (H - TOP);
		let best = 18 ** 2;
		let hit: number | null = null;
		kernels.forEach((k, i) => {
			const d = ((sorted ? k.sx : k.x) - px) ** 2 + ((sorted ? k.sy : k.y) - py) ** 2;
			if (d < best) {
				best = d;
				hit = i;
			}
		});
		picked = hit;
	}

	const active = $derived(picked === null ? null : kernels[picked]);
</script>

<section class="hero tone-blue">
	<div class="inner">
		<header>
			<h1>
				<button
					onclick={() => {
						take++;
						sorted = false;
						picked = null;
					}}
				>
					{#key take}<Clapperboard title="{YEAR} Wrapped" />{/key}
				</button>
			</h1>
			<p>You watched {watches.length} movies, shows, and specials this year.</p>
		</header>

		<div class="stage">
			<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
			<svg
				bind:this={svg}
				viewBox="0 {TOP} {W} {H - TOP}"
				class={['chart', sorted && 'sorted']}
				role="img"
				aria-label="A bucket of {watches.length} popcorn kernels: {counts
					.map((c) => `${c.n} ${c.label}`)
					.join('; ')}"
				onclick={pick}
				onpointermove={(e) => e.pointerType === 'mouse' && pick(e)}
				onpointerleave={(e) => e.pointerType === 'mouse' && (picked = null)}
			>
				<path class="bucket back" d="M44 {RIM - 6}H306L300 {RIM + 30}H50Z" fill="#8c2c62" />

				{#key take}{#each kernels as k, i (k.e.id)}
					<g
						class="spot"
						style:transform="translate({(sorted ? k.sx : k.x).toFixed(1)}px,{(sorted
							? k.sy
							: k.y
						).toFixed(1)}px)"
						style:transition-delay="{((i * 37) % 260) + (sorted ? 120 : 0)}ms"
					>
						<g
							class="pop"
							style:--dx="{(W / 2 - k.x).toFixed(0)}px"
							style:--dy="{(RIM + 30 - k.y).toFixed(0)}px"
							style:animation-delay="{950 + i * 9}ms"
						>
							<Kernel kind={k.kind} turn={k.turn} size={k.kind === 'burnt' ? 0.98 : 0.8} />
						</g>
					</g>
				{/each}{/key}

				<g class="bucket">
					<clipPath id="bucket-clip"><path d="M44 {RIM}H306L280 412Q278 418 272 418H78Q72 418 70 412Z" /></clipPath>
					<g clip-path="url(#bucket-clip)">
						<rect x="40" y={RIM} width="270" height="190" fill="var(--corn)" />
						{#each [0, 1, 2, 3] as s}
							<path
								d="M{44 + s * 74.8} {RIM}h37.4L{70 + s * 60 + 30} 420h-30Z"
								fill="var(--pink)"
							/>
						{/each}
					</g>
					<!-- Scalloped paper rim -->
					<path
						d="M40 {RIM - 6}H310V{RIM + 6}{Array.from({ length: 9 }, () => 'a15 13 0 0 1-30 0').join('')}Z"
						fill="var(--hot)"
					/>
					<circle cx="175" cy="330" r="47" fill="var(--hot)" />
					<text x="175" y="341" text-anchor="middle" class="year">{YEAR}</text>
				</g>

				{#if active}
					<circle cx={sorted ? active.sx : active.x} cy={sorted ? active.sy : active.y} r="12" class="ring" />
				{/if}

				<g class="axis">
					<line x1={LEFT} x2={LEFT + COL * 10} y1={BASE + 2} y2={BASE + 2} stroke="var(--ink)" stroke-width="2" />
					{#each Array.from({ length: 11 }, (_, i) => i) as t}
						<text x={LEFT + COL * t} y={BASE + 20} text-anchor="middle">{t}</text>
					{/each}
					{#each stacked as n, c}
						<text
							class="strong"
							x={LEFT + COL * (c + 0.5)}
							y={BASE - 20 - Math.ceil(n / 2) * 14}
							text-anchor="middle">{n}</text
						>
					{/each}
				</g>
			</svg>

			<div class="readout" aria-live="polite">
				{#if active}
					<span class="title">{active.e.title}</span>
					<b>{fmtRating(active.e.rating)}</b>
				{:else}
					<span class="hint">Tap a kernel to see the title</span>
				{/if}
			</div>
			<button class="sort" onclick={() => ((sorted = !sorted), (picked = null))}>
				{sorted ? 'Back in the bucket' : 'Sort by score'}
			</button>

			<ul class="counts">
				{#each counts as c}
					<li>
						<svg viewBox="-13 -13 26 26" aria-hidden="true"><Kernel kind={c.kind} size={c.kind === 'burnt' ? 1.3 : 1} /></svg>
						<strong class="display">{c.n}</strong>
						<span>{c.label}</span>
					</li>
				{/each}
			</ul>
		</div>
	</div>
</section>

<style>
	.hero {
		padding-block: 1.6rem 4.5rem;
		overflow: clip;
	}
	.inner {
		max-width: 76rem;
		margin-inline: auto;
		padding-inline: var(--gutter);
	}
	h1 button {
		display: block;
		width: 100%;
		max-width: 34rem;
		margin-inline: auto;
	}
	p {
		text-wrap: balance;
		margin-top: 1.1rem;
		font-size: 1.15rem;
	}
	.stage {
		margin-top: 0;
		max-width: 34rem;
		margin-inline: auto;
	}
	.chart {
		cursor: pointer;
	}
	.spot {
		transition: transform 900ms var(--ease);
	}
	.pop {
		animation: pop 760ms cubic-bezier(0.3, 0.6, 0.5, 1) backwards;
	}
	@keyframes pop {
		0% {
			transform: translate(var(--dx), var(--dy)) scale(0.2);
		}
		55% {
			transform: translate(calc(var(--dx) * 0.2), -46px) scale(1.15) rotate(70deg);
		}
		85% {
			transform: translate(0, 3px) scale(0.95);
		}
	}
	.ring {
		fill: none;
		stroke: var(--corn);
		stroke-width: 2.5;
	}
	.bucket {
		transition:
			transform 600ms var(--ease),
			opacity 300ms ease;
	}
	.sorted .bucket {
		transform: translateY(120px);
		opacity: 0;
	}
	.year {
		font-family: var(--display);
		font-size: 33px;
		fill: var(--corn);
	}
	.axis {
		opacity: 0;
		transition: opacity 300ms ease;
	}
	.sorted .axis {
		opacity: 1;
		transition-delay: 700ms;
	}
	.sort {
		margin-top: 0.3rem;
		background: var(--butter);
		color: var(--grape);
		font-weight: 700;
		padding: 0.7rem 1.2rem;
		border-radius: 99px;
		transition: transform 200ms var(--spring);
	}
	.sort:active {
		transform: scale(0.94);
	}
	.hint {
		color: var(--ink-muted);
		font-size: 0.95rem;
	}
	.readout {
		margin-top: 0.1rem;
		height: 2.7rem;
	}
	.counts {
		display: grid;
		grid-template-columns: repeat(3, 1fr);
		gap: 0.75rem;
		margin-top: 1.4rem;
	}
	.counts li {
		display: grid;
		grid-template-columns: auto 1fr;
		align-items: center;
		column-gap: 0.4rem;
		line-height: 1.15;
	}
	.counts svg {
		width: 1.7rem;
	}
	.counts strong {
		font-size: 1.9rem;
		line-height: 1;
	}
	.counts span {
		grid-column: 1 / -1;
		font-size: 0.88rem;
		margin-top: 0.3rem;
	}
	@media (min-width: 900px) {
		.hero {
			min-height: 100svh;
			display: grid;
			align-items: center;
		}
		.inner {
			width: 100%;
			display: grid;
			grid-template-columns: 1fr 1fr;
			align-items: center;
			gap: 3rem;
		}
		p {
			margin-top: 2rem;
			font-size: 1.4rem;
		}
		.stage {
			width: 100%;
			max-width: min(34rem, 60svh);
			margin-top: 0;
		}
	}
</style>
