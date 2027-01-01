<script lang="ts">
	import { reveal } from '$lib/actions/reveal';
	import Dropdown from '$lib/components/Dropdown.svelte';
	import Kernel from '$lib/components/Kernel.svelte';
	import WatchRows from '$lib/components/WatchRows.svelte';
	import { fmtRating, jpmdb } from '$lib/data';
	import { detail } from '$lib/detail.svelte';
	import { jitter, mean, tier, YEAR } from '$lib/stats';

	const RUN = 10;
	let stageW = $state(350);
	let year = $state(YEAR);
	let picked = $state<number | null>(null);
	let svg: SVGSVGElement;

	const W = $derived(Math.max(320, stageW));
	const H = $derived(W < 700 ? 340 : 420);
	const L = 22;
	const T = 30;
	const B = 30;

	const list = $derived(jpmdb.entries.filter((e) => e.watched_year === year));
	const x = $derived((i: number) => L + 8 + (i / Math.max(1, list.length - 1)) * (W - L - 16));
	const y = $derived((r: number) => T + (1 - r / 10) * (H - T - B));
	const size = $derived(W < 700 ? 0.4 : 0.66);

	const wave = $derived(
		list.map((e, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(e.trend_year).toFixed(1)}`).join('')
	);

	// Best and worst ten-in-a-row
	const runs = $derived.by(() => {
		const all = list
			.slice(0, list.length - RUN + 1)
			.map((_, i) => ({ i, avg: mean(list.slice(i, i + RUN).map((e) => e.rating)) }));
		const hot = all.reduce((a, b) => (b.avg > a.avg ? b : a));
		const cold = all.reduce((a, b) => (b.avg < a.avg ? b : a));
		return { hot, cold };
	});

	// Shaded bands. Streaks that touch become one band; labels that would collide get nudged apart.
	const bands = $derived.by(() => {
		const { hot, cold } = runs;
		const hotFirst = hot.i < cold.i;
		const [a, b] = hotFirst ? [hot, cold] : [cold, hot];
		const box = (from: number, to: number) => ({ x0: x(from) - 5, x1: x(to) + 5 });

		if (b.i - (a.i + RUN) <= 3) {
			const both = box(a.i, b.i + RUN - 1);
			const label = hotFirst ? 'Hot then cold streak' : 'Cold then hot streak';
			const fill = hotFirst ? 'url(#hot-cold)' : 'url(#cold-hot)';
			return [{ ...both, fill, label, at: keepIn((both.x0 + both.x1) / 2, 64) }];
		}

		const first = box(a.i, a.i + RUN - 1);
		const second = box(b.i, b.i + RUN - 1);
		let at1 = keepIn((first.x0 + first.x1) / 2, 36);
		let at2 = keepIn((second.x0 + second.x1) / 2, 36);
		const squeeze = Math.max(0, 80 - (at2 - at1)) / 2;
		at1 = keepIn(at1 - squeeze, 36);
		at2 = keepIn(Math.max(at2 + squeeze, at1 + 80), 36);
		at1 = Math.min(at1, at2 - 80);
		const fills = ['var(--butter)', 'var(--grape)'];
		const labels = ['Hot streak', 'Cold streak'];
		const k = hotFirst ? 0 : 1;
		return [
			{ ...first, fill: fills[k], label: labels[k], at: at1 },
			{ ...second, fill: fills[1 - k], label: labels[1 - k], at: at2 }
		];
	});
	const keepIn = (at: number, half: number) => Math.min(W - half, Math.max(half, at));

	function pick(ev: PointerEvent | MouseEvent) {
		const box = svg.getBoundingClientRect();
		const px = ((ev.clientX - box.left) / box.width) * W;
		const py = ((ev.clientY - box.top) / box.height) * H;
		let best = Infinity;
		list.forEach((e, i) => {
			const d = (x(i) - px) ** 2 + (y(e.rating) - py) ** 2 * 0.35;
			if (d < best) {
				best = d;
				picked = i;
			}
		});
	}

	// A finger has to find a title first, then tap its name. A mouse already has it on hover.
	function click(ev: MouseEvent) {
		pick(ev);
		if ((ev as PointerEvent).pointerType === 'mouse') detail.entry = active;
	}

	const active = $derived(picked === null ? null : list[picked]);
</script>

<div class="year">
	<Dropdown
		label="Year"
		options={[...jpmdb.meta.years].reverse().map((y) => ({ value: String(y), label: String(y) }))}
		value={String(year)}
		onchange={(v) => {
			year = Number(v);
			picked = null;
		}}
	/>
</div>

<div class="readout">
	{#if active}
		<span>
			<button class="title" onclick={() => (detail.entry = active)}>{active.title}</button>
			<small>#{active.watched_order}{active.imdb === null ? '' : `, IMDb ${fmtRating(active.imdb)}`}</small>
		</span>
		<b>{fmtRating(active.rating)}</b>
	{:else}
		<span>Tap or drag to see titles</span>
	{/if}
</div>

<div class="stage" bind:clientWidth={stageW} {@attach reveal}>
	<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
	<svg
		bind:this={svg}
		viewBox="0 0 {W} {H}"
		class="chart"
		role="img"
		aria-label="Every {year} score from first watch to last, with a line following the general mood"
		onclick={click}
		onpointermove={pick}
		onpointerleave={(e) => e.pointerType === 'mouse' && (picked = null)}
	>
		{#each [0, 5, 10] as t}
			<line x1={L} x2={W} y1={y(t)} y2={y(t)} stroke="var(--rule)" />
			<text x={L - 7} y={y(t) + 4} text-anchor="end">{t}</text>
		{/each}

		<defs>
			{#each [['hot-cold', 'var(--butter)', 'var(--grape)'], ['cold-hot', 'var(--grape)', 'var(--butter)']] as [id, from, to]}
				<linearGradient {id}>
					<stop offset="0.4" stop-color={from} />
					<stop offset="0.6" stop-color={to} />
				</linearGradient>
			{/each}
		</defs>
		{#each bands as b}
			<rect x={b.x0} y={T - 8} width={b.x1 - b.x0} height={H - T - B + 16} rx="9" fill={b.fill} opacity="0.34" />
			<text class="strong" x={b.at} y={T - 15} text-anchor="middle">{b.label}</text>
		{/each}

		{#key year}
			{#each list as e, i (e.id)}
				<g
					class="drop"
					transform="translate({x(i).toFixed(1)},{y(e.rating).toFixed(1)})"
				>
					<g class="fall" style:animation-delay="{i * 5}ms">
						<Kernel kind={tier(e.rating)} turn={jitter(i) * 360} size={tier(e.rating) === 'burnt' ? size * 1.25 : size} />
					</g>
				</g>
			{/each}
			<path d={wave} pathLength="1" class="wave under" />
			<path d={wave} pathLength="1" class="wave" />
		{/key}

		{#if active && picked !== null}
			<line x1={x(picked)} x2={x(picked)} y1={T} y2={H - B} stroke="var(--ink)" stroke-dasharray="2 4" />
			<circle cx={x(picked)} cy={y(active.rating)} r="9" fill="none" stroke="var(--ink)" stroke-width="2.5" />
		{/if}

		<text x={L} y={H - 4}>First watch</text>
		<text x={W} y={H - 4} text-anchor="end">Last watch</text>
	</svg>
</div>

<div class="runs">
	{#each [{ r: runs.hot, t: 'Best ten in a row' }, { r: runs.cold, t: 'Worst ten in a row' }] as s}
		<div>
			<h3><strong class="display">{fmtRating(s.r.avg)}</strong><span>{s.t}<small>Average score, #{s.r.i + 1} to #{s.r.i + RUN}</small></span></h3>
			<WatchRows entries={list.slice(s.r.i, s.r.i + RUN)} />
		</div>
	{/each}
</div>

<style>
	.year {
		width: 7rem;
	}
	.stage {
		margin-top: 0.75rem;
		min-height: 340px;
	}
	.chart {
		cursor: crosshair;
	}
	.fall {
		opacity: 0;
	}
	:global(.is-visible) .fall {
		animation: fall 500ms var(--spring) both;
	}
	@keyframes fall {
		from {
			opacity: 0;
			transform: translateY(-60px);
		}
		to {
			opacity: 1;
			transform: none;
		}
	}
	.wave {
		fill: none;
		stroke: var(--pink);
		stroke-width: 4;
		stroke-linecap: round;
		stroke-linejoin: round;
		stroke-dasharray: 1;
		stroke-dashoffset: 1;
	}
	.under {
		stroke: var(--blue);
		stroke-width: 9;
	}
	:global(.is-visible) .wave {
		animation: draw 1700ms 500ms ease-in-out forwards;
	}
	@keyframes draw {
		to {
			stroke-dashoffset: 0;
		}
	}
	.runs {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(min(18rem, 100%), 1fr));
		gap: 2.5rem 4rem;
		margin-top: 2rem;
	}
	h3 {
		display: flex;
		align-items: center;
		gap: 0.9rem;
		margin-bottom: 0.7rem;
		font-size: 1.15rem;
		line-height: 1.2;
	}
	h3 strong {
		font-size: 3rem;
		line-height: 1;
	}
	small {
		display: block;
		font-weight: 400;
		font-size: 0.9rem;
		color: var(--ink-muted);
	}
</style>
