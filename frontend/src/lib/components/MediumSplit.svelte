<script lang="ts">
	import { fmtRating, fmtSigned, jpmdb, smoothPath } from '$lib/data';

	let hoveredYear = $state<number | null>(null);

	const years = jpmdb.meta.years;
	const yearly = jpmdb.yearly;

	const activeYear = $derived(
		yearly.find((y) => y.year === hoveredYear) ?? yearly[yearly.length - 1]
	);

	// Panel A: Stacked format share ribbon (Film, TV, Short, Special)
	const W = 540;
	const H = 310;
	const PAD = { top: 24, right: 18, bottom: 34, left: 38 };
	const innerW = W - PAD.left - PAD.right;
	const innerH = H - PAD.top - PAD.bottom;

	function xPos(idx: number): number {
		return PAD.left + (idx / (years.length - 1)) * innerW;
	}

	function yShare(share: number): number {
		return PAD.top + (1 - share) * innerH;
	}

	const formatOrder = ['Film', 'TV', 'Short', 'Special'] as const;
	const formatColors: Record<string, string> = {
		Film: 'var(--vermilion)',
		TV: 'var(--cobalt)',
		Short: 'var(--ochre)',
		Special: 'var(--sage)'
	};

	const shareLookup = new Map<string, number>();
	for (const pt of jpmdb.format_yearly) {
		shareLookup.set(`${pt.year}:${pt.format}`, pt.share);
	}

	const stackedLayers = $derived.by(() => {
		const cumPrev = years.map(() => 0);
		return formatOrder.map((fmt) => {
			const topPts: [number, number][] = [];
			const botPts: [number, number][] = [];
			years.forEach((yr, idx) => {
				const s = shareLookup.get(`${yr}:${fmt}`) ?? 0;
				const base = cumPrev[idx];
				const next = Math.min(1, base + s);
				botPts.push([xPos(idx), yShare(base)]);
				topPts.push([xPos(idx), yShare(next)]);
				cumPrev[idx] = next;
			});
			const topLine = smoothPath(topPts, 0.16);
			const botRev = [...botPts].reverse();
			const botLine = botRev
				.map(([x, y]) => `L ${x.toFixed(1)} ${y.toFixed(1)}`)
				.join(' ');
			return {
				format: fmt,
				color: formatColors[fmt],
				path: `${topLine} ${botLine} Z`,
				topLine
			};
		});
	});

	// Panel B: Rating gap dumbbell (TV mean vs Film mean per year)
	const yMin = 5.5;
	const yMax = 9.0;
	function yRate(r: number): number {
		return PAD.top + ((yMax - r) / (yMax - yMin)) * innerH;
	}

	const filmLine = smoothPath(
		yearly.map((y, i) => [xPos(i), yRate(y.film_mean ?? 7)]),
		0.18
	);
	const tvLine = smoothPath(
		yearly.map((y, i) => [xPos(i), yRate(y.tv_mean ?? 7.5)]),
		0.18
	);

	const ratingTicks = [6, 7, 8, 9];
	const shareTicks = [0, 0.25, 0.5, 0.75, 1];
</script>

<div class="medium-readout">
	<div class="mono mr-year">{activeYear.year}</div>
	<div class="mr-stats mono">
		<span>
			<i class="swatch" style:background="var(--vermilion)"></i>
			Film {activeYear.film_count} ({Math.round((activeYear.film_count / activeYear.count) * 100)}%) · <strong>{fmtRating(activeYear.film_mean, 2)}</strong>
		</span>
		<span>
			<i class="swatch" style:background="var(--cobalt)"></i>
			TV {activeYear.tv_count} ({Math.round((activeYear.tv_count / activeYear.count) * 100)}%) · <strong>{fmtRating(activeYear.tv_mean, 2)}</strong>
		</span>
		<span class="mr-gap">
			TV premium <strong>{fmtSigned((activeYear.tv_mean ?? 0) - (activeYear.film_mean ?? 0), 2)}</strong>
		</span>
	</div>
</div>

<div class="split-grid">
	<!-- Left Panel: Composition Shift -->
	<div class="panel">
		<div class="panel-kicker mono">Share of annual watches</div>
		<svg
			viewBox="0 0 {W} {H}"
			class="panel-svg"
			role="img"
			aria-label="Annual watch share by medium from 2016 to 2026"
		>
			{#each shareTicks as t}
				<line
					x1={PAD.left}
					x2={W - PAD.right}
					y1={yShare(t)}
					y2={yShare(t)}
					stroke="var(--rule)"
					stroke-dasharray="2 4"
				/>
				<text x={PAD.left - 8} y={yShare(t) + 3.5} text-anchor="end" class="axis-label">
					{Math.round(t * 100)}%
				</text>
			{/each}

			{#each stackedLayers as layer}
				<path
					d={layer.path}
					fill={layer.color}
					opacity={layer.format === 'Film' ? 0.22 : layer.format === 'TV' ? 0.58 : 0.65}
				/>
				<path
					d={layer.topLine}
					fill="none"
					stroke={layer.color}
					stroke-width="1.35"
					opacity="0.85"
				/>
			{/each}

			<!-- Interactive year columns -->
			{#each years as yr, i}
				{const x = $derived(xPos(i))}
				{const colW = $derived(innerW / (years.length - 1))}
				<!-- svelte-ignore a11y_no_static_element_interactions -->
				<g
					onpointerenter={() => (hoveredYear = yr)}
					onpointerleave={() => (hoveredYear = null)}
					style="cursor: pointer"
				>
					<rect
						x={x - colW / 2}
						y={PAD.top}
						width={colW}
						height={innerH}
						fill="transparent"
					/>
					{#if hoveredYear === yr || (hoveredYear === null && yr === 2026)}
						<line
							x1={x}
							x2={x}
							y1={PAD.top}
							y2={H - PAD.bottom}
							stroke="var(--ink)"
							stroke-width="1"
							opacity="0.45"
						/>
					{/if}
					{#if i % 2 === 0 || yr === 2026}
						<text
							x={x}
							y={H - PAD.bottom + 18}
							text-anchor="middle"
							class="axis-label"
							style:fill={yr === activeYear.year ? 'var(--ink)' : 'var(--ink-muted)'}
						>
							{yr === 2016 || yr === 2026 ? yr : `'${String(yr).slice(2)}`}
						</text>
					{/if}
				</g>
			{/each}

			<!-- Direct labels -->
			<text x={xPos(2)} y={yShare(0.32)} text-anchor="middle" class="callout-label">
				Film
			</text>
			<text
				x={xPos(2.4)}
				y={yShare(0.76)}
				text-anchor="middle"
				class="callout-label"
				style:fill="var(--paper)"
			>
				TV peak · 31%
			</text>
			<text x={xPos(9.6)} y={yShare(0.84)} text-anchor="end" class="callout-meta">
				TV 6.6% in ’26
			</text>
		</svg>
	</div>

	<!-- Right Panel: Rating Gap Dumbbell -->
	<div class="panel">
		<div class="panel-kicker mono">Mean rating · TV vs Film</div>
		<svg
			viewBox="0 0 {W} {H}"
			class="panel-svg"
			role="img"
			aria-label="Annual mean rating comparison between TV and Film from 2016 to 2026"
		>
			{#each ratingTicks as t}
				<line
					x1={PAD.left}
					x2={W - PAD.right}
					y1={yRate(t)}
					y2={yRate(t)}
					stroke="var(--rule)"
					stroke-dasharray="2 4"
				/>
				<text x={PAD.left - 8} y={yRate(t) + 3.5} text-anchor="end" class="axis-label">
					{t.toFixed(0)}
				</text>
			{/each}

			<!-- Connecting vertical stems for each year -->
			{#each yearly as y, i}
				{const x = $derived(xPos(i))}
				{const yF = $derived(yRate(y.film_mean ?? 7))}
				{const yT = $derived(yRate(y.tv_mean ?? 7.5))}
				{const isActive = $derived(y.year === activeYear.year)}
				<line
					x1={x}
					x2={x}
					y1={yT}
					y2={yF}
					stroke="var(--cobalt)"
					stroke-width={isActive ? 2.5 : 1.5}
					opacity={isActive ? 0.85 : 0.32}
				/>
			{/each}

			<path
				d={tvLine}
				fill="none"
				stroke="var(--cobalt)"
				stroke-width="2.2"
				class="draw-line"
				style="--path-len: 1200"
			/>
			<path
				d={filmLine}
				fill="none"
				stroke="var(--vermilion)"
				stroke-width="2.2"
				class="draw-line"
				style="--path-len: 1200"
			/>

			{#each yearly as y, i}
				{const x = $derived(xPos(i))}
				{const yF = $derived(yRate(y.film_mean ?? 7))}
				{const yT = $derived(yRate(y.tv_mean ?? 7.5))}
				{const isActive = $derived(y.year === activeYear.year)}
				{const colW = $derived(innerW / (years.length - 1))}
				<!-- svelte-ignore a11y_no_static_element_interactions -->
				<g
					onpointerenter={() => (hoveredYear = y.year)}
					onpointerleave={() => (hoveredYear = null)}
					style="cursor: pointer"
				>
					<rect
						x={x - colW / 2}
						y={PAD.top}
						width={colW}
						height={innerH}
						fill="transparent"
					/>
					<circle
						cx={x}
						cy={yT}
						r={isActive ? 5.5 : 3.6}
						fill="var(--cobalt)"
						stroke="var(--paper)"
						stroke-width="1.5"
					/>
					<circle
						cx={x}
						cy={yF}
						r={isActive ? 5.5 : 3.6}
						fill="var(--vermilion)"
						stroke="var(--paper)"
						stroke-width="1.5"
					/>
					{#if isActive}
						<text x={x} y={yT - 10} text-anchor="middle" class="callout-meta" style:fill="var(--cobalt)">
							{fmtRating(y.tv_mean, 2)}
						</text>
						<text x={x} y={yF + 16} text-anchor="middle" class="callout-meta" style:fill="var(--vermilion)">
							{fmtRating(y.film_mean, 2)}
						</text>
					{/if}
					{#if i % 2 === 0 || y.year === 2026}
						<text
							x={x}
							y={H - PAD.bottom + 18}
							text-anchor="middle"
							class="axis-label"
							style:fill={isActive ? 'var(--ink)' : 'var(--ink-muted)'}
						>
							{y.year === 2016 || y.year === 2026 ? y.year : `'${String(y.year).slice(2)}`}
						</text>
					{/if}
				</g>
			{/each}

			<!-- Direct end-of-line labels -->
			<text x={xPos(0) + 6} y={yRate(8.72)} class="callout-label" style:fill="var(--cobalt)">
				TV · 7.79 avg
			</text>
			<text x={xPos(4)} y={yRate(6.15)} text-anchor="middle" class="callout-label" style:fill="var(--vermilion)">
				Film · 6.88 avg
			</text>
		</svg>
	</div>
</div>

<div class="legend split-legend">
	<span class="legend-item"><span class="swatch" style:background="var(--vermilion)"></span>Film</span>
	<span class="legend-item"><span class="swatch" style:background="var(--cobalt)"></span>TV & Miniseries</span>
	<span class="legend-item"><span class="swatch" style:background="var(--ochre)"></span>Short</span>
	<span class="legend-item"><span class="swatch" style:background="var(--sage)"></span>Special</span>
</div>

<style>
	.medium-readout {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		justify-content: space-between;
		gap: 0.5rem 1.5rem;
		padding-bottom: 0.75rem;
		margin-bottom: 1.25rem;
		border-bottom: 1px solid var(--rule);
	}

	.mr-year {
		font-size: 0.85rem;
		color: var(--vermilion);
		font-weight: 600;
	}

	.mr-stats {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem 1.5rem;
		font-size: 0.76rem;
		color: var(--ink-muted);
	}

	.mr-stats span {
		display: inline-flex;
		align-items: center;
		gap: 0.38rem;
	}

	.mr-stats strong {
		color: var(--ink);
		font-weight: 600;
	}

	.mr-gap strong {
		color: var(--cobalt);
	}

	.split-grid {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 2.25rem;
	}

	@media (max-width: 820px) {
		.split-grid {
			grid-template-columns: 1fr;
			gap: 1.75rem;
		}
	}

	.panel-kicker {
		font-size: 0.7rem;
		letter-spacing: 0.1em;
		text-transform: uppercase;
		color: var(--ink-muted);
		margin-bottom: 0.45rem;
	}

	.panel-svg {
		display: block;
		width: 100%;
		height: auto;
	}

	.split-legend {
		margin-top: 1rem;
		padding-top: 0.65rem;
		border-top: 1px solid var(--rule);
	}
</style>
