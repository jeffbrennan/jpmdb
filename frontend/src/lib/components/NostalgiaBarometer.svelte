<script lang="ts">
	import { fmtRating, imdbUrl, jpmdb } from '$lib/data';

	type SeriesKey = 'new' | 'nostalgia';

	const years = jpmdb.meta.years;
	const yearly = jpmdb.yearly;
	const latest = yearly[yearly.length - 1];

	let stageW = $state(980);
	let hoveredYear = $state<number | null>(null);
	let hoveredSeries = $state<SeriesKey | null>(null);
	let pinnedSeries = $state<SeriesKey | null>(null);

	const activeSeries = $derived(hoveredSeries ?? pinnedSeries);
	const isCompact = $derived(stageW > 0 && stageW < 600);

	const W = $derived(isCompact ? 420 : 980);
	const H = $derived(isCompact ? 265 : 295);
	const PAD = $derived(
		isCompact
			? { top: 28, right: 18, bottom: 34, left: 34 }
			: { top: 28, right: 26, bottom: 38, left: 42 }
	);
	const innerW = $derived(W - PAD.left - PAD.right);
	const innerH = $derived(H - PAD.top - PAD.bottom);

	function xYear(i: number): number {
		return PAD.left + (i / Math.max(1, years.length - 1)) * innerW;
	}

	function yVal(v: number): number {
		const minV = 5.4;
		const maxV = 8.4;
		const c = Math.max(minV, Math.min(maxV, v));
		return PAD.top + ((maxV - c) / (maxV - minV)) * innerH;
	}

	const newPath = $derived(
		yearly
			.map((y, i) => `${i === 0 ? 'M' : 'L'}${xYear(i).toFixed(1)},${yVal(y.new_mean ?? 7).toFixed(1)}`)
			.join(' ')
	);

	const nostalgiaPath = $derived(
		yearly
			.map(
				(y, i) =>
					`${i === 0 ? 'M' : 'L'}${xYear(i).toFixed(1)},${yVal(y.nostalgia_mean ?? 6.5).toFixed(1)}`
			)
			.join(' ')
	);

	const activeYear = $derived(
		yearly.find((y) => y.year === (hoveredYear ?? jpmdb.meta.latest_year)) ??
			yearly[yearly.length - 1]
	);

	const activeDiff = $derived(
		activeYear.nostalgia_mean !== null && activeYear.new_mean !== null
			? activeYear.nostalgia_mean - activeYear.new_mean
			: null
	);

	function togglePin(key: SeriesKey) {
		pinnedSeries = pinnedSeries === key ? null : key;
	}

	function onMouseYearEnter(e: PointerEvent, yr: number) {
		if (e.pointerType !== 'mouse') return;
		hoveredYear = yr;
	}

	function onMouseLeave(e: PointerEvent) {
		if (e.pointerType !== 'mouse') return;
		hoveredYear = null;
	}

	function onLegendEnter(e: PointerEvent, key: SeriesKey) {
		if (e.pointerType !== 'mouse') return;
		hoveredSeries = key;
	}

	function onLegendLeave(e: PointerEvent) {
		if (e.pointerType !== 'mouse') return;
		hoveredSeries = null;
	}
</script>

<!-- Fixed-height 3-column readout: never wraps or shifts layout when switching years -->
<dl class="stat-strip mono">
	<div class="stat-cell">
		<dt>{activeYear.year}</dt>
		<dd
			class="stat-accent"
			style:color={activeDiff !== null && activeDiff >= 0 ? 'var(--ochre)' : 'var(--vermilion)'}
		>
			{#if activeDiff !== null}
				{activeDiff >= 0
					? `Old +${activeDiff.toFixed(2)}`
					: `New +${Math.abs(activeDiff).toFixed(2)}`}
			{:else}
				–
			{/if}
		</dd>
	</div>
	<div class="stat-cell">
		<dt>
			<span class="swatch" style:background="var(--vermilion)"></span>
			New
		</dt>
		<dd>
			<strong>{fmtRating(activeYear.new_mean, 2)}</strong>
			<span class="stat-sub">{Math.round(activeYear.new_share * 100)}%</span>
		</dd>
	</div>
	<div class="stat-cell">
		<dt>
			<span class="swatch" style:background="var(--ochre)"></span>
			Throwbacks
		</dt>
		<dd>
			<strong>{fmtRating(activeYear.nostalgia_mean, 2)}</strong>
			<span class="stat-sub">{Math.round(activeYear.nostalgia_share * 100)}%</span>
		</dd>
	</div>
</dl>

<!-- Single High-Signal Trajectory Chart -->
<div class="trajectory-wrap" bind:clientWidth={stageW}>
	<svg
		viewBox="0 0 {W} {H}"
		class="traj-svg"
		role="img"
		aria-label="New releases versus throwbacks average score from 2016 to 2026"
		onpointerleave={onMouseLeave}
	>
		{#each [5.5, 6.0, 6.5, 7.0, 7.5, 8.0] as r}
			<line
				x1={PAD.left}
				x2={W - PAD.right}
				y1={yVal(r)}
				y2={yVal(r)}
				stroke="var(--rule)"
				stroke-dasharray="2 4"
			/>
			<text x={PAD.left - 8} y={yVal(r) + 3.5} text-anchor="end" class="axis-label">
				{r.toFixed(1)}
			</text>
		{/each}

		<!-- Highlight 2026 flip column -->
		<rect
			x={xYear(years.length - 1) - (isCompact ? 16 : 24)}
			y={PAD.top}
			width={isCompact ? 32 : 48}
			height={innerH}
			fill="var(--ochre-soft)"
			opacity="0.32"
		/>

		<path
			d={newPath}
			fill="none"
			stroke="var(--vermilion)"
			stroke-width={activeSeries === 'new' ? 3.2 : 2.4}
			opacity={activeSeries === 'nostalgia' ? 0.16 : 1}
			class="draw-line"
			style="--path-len: 1400"
		/>
		<path
			d={nostalgiaPath}
			fill="none"
			stroke="var(--ochre)"
			stroke-width={activeSeries === 'nostalgia' ? 3.4 : 2.6}
			opacity={activeSeries === 'new' ? 0.16 : 1}
			class="draw-line"
			style="--path-len: 1400"
		/>

		{#each yearly as y, i}
			{const x = $derived(xYear(i))}
			{const yN = $derived(yVal(y.new_mean ?? 7))}
			{const yO = $derived(yVal(y.nostalgia_mean ?? 6.5))}
			{const isActive = $derived(y.year === activeYear.year)}
			{const colW = $derived(innerW / (years.length - 1))}
			{const showLabel = $derived(!isCompact || i % 2 === 0 || y.year === 2026)}
			<!-- svelte-ignore a11y_click_events_have_key_events -->
			<!-- svelte-ignore a11y_no_static_element_interactions -->
			<g
				onpointerenter={(e) => onMouseYearEnter(e, y.year)}
				onclick={() => (hoveredYear = hoveredYear === y.year ? null : y.year)}
			>
				<rect x={x - colW / 2} y={PAD.top} width={colW} height={innerH} fill="transparent" />
				{#if isActive}
					<line
						x1={x}
						x2={x}
						y1={PAD.top}
						y2={H - PAD.bottom}
						stroke="var(--ink-faint)"
						stroke-dasharray="3 3"
					/>
				{/if}
				<circle
					cx={x}
					cy={yN}
					r={isActive ? 5.2 : 3.8}
					fill="var(--vermilion)"
					stroke="var(--paper)"
					stroke-width="1.5"
					opacity={activeSeries === 'nostalgia' ? 0.16 : 1}
				/>
				<circle
					cx={x}
					cy={yO}
					r={isActive ? 5.2 : 3.8}
					fill="var(--ochre)"
					stroke="var(--paper)"
					stroke-width="1.5"
					opacity={activeSeries === 'new' ? 0.16 : 1}
				/>
				{#if showLabel}
					<text
						x={x}
						y={H - PAD.bottom + 20}
						text-anchor="middle"
						class="axis-label"
						fill={isActive ? 'var(--vermilion)' : undefined}
					>
						{isCompact && y.year !== 2016 && y.year !== 2026
							? `'${String(y.year).slice(2)}`
							: y.year}
					</text>
				{/if}
			</g>
		{/each}

		<!-- Direct 2026 callouts -->
		<text
			x={xYear(years.length - 1) - 8}
			y={yVal(latest.nostalgia_mean ?? 7.4) - 12}
			text-anchor="end"
			class="callout-meta"
			fill="var(--ochre)"
			opacity={activeSeries === 'new' ? 0.2 : 1}
		>
			Throwbacks {fmtRating(latest.nostalgia_mean, 2)}
		</text>
		<text
			x={xYear(years.length - 1) - 8}
			y={yVal(latest.new_mean ?? 6.6) + 18}
			text-anchor="end"
			class="callout-meta"
			fill="var(--vermilion)"
			opacity={activeSeries === 'nostalgia' ? 0.2 : 1}
		>
			New {fmtRating(latest.new_mean, 2)}
		</text>
	</svg>

	<!-- Interactive Hover-to-Highlight Legend -->
	<div class="legend-bar">
		<div class="legend" role="group" aria-label="Highlight era">
			<button
				type="button"
				class={[
					'legend-btn',
					activeSeries === 'new' && 'is-active',
					activeSeries !== null && activeSeries !== 'new' && 'is-dim'
				]}
				aria-pressed={pinnedSeries === 'new'}
				onpointerenter={(e) => onLegendEnter(e, 'new')}
				onpointerleave={onLegendLeave}
				onclick={() => togglePin('new')}
			>
				<span class="swatch-line" style:background="var(--vermilion)"></span>
				<span>New (≤1 yr)</span>
			</button>
			<button
				type="button"
				class={[
					'legend-btn',
					activeSeries === 'nostalgia' && 'is-active',
					activeSeries !== null && activeSeries !== 'nostalgia' && 'is-dim'
				]}
				aria-pressed={pinnedSeries === 'nostalgia'}
				onpointerenter={(e) => onLegendEnter(e, 'nostalgia')}
				onpointerleave={onLegendLeave}
				onclick={() => togglePin('nostalgia')}
			>
				<span class="swatch-line" style:background="var(--ochre)"></span>
				<span>Throwbacks (16+ yrs)</span>
			</button>
		</div>
	</div>
</div>

<!-- Wrapped Highlight Strip: Favorite 2026 Throwbacks -->
{#if jpmdb.meta.top_nostalgia_latest.length > 0}
	<div class="throwback-strip">
		<span class="mono strip-kicker">Top 2026 throwbacks</span>
		<div class="throwback-grid">
			{#each jpmdb.meta.top_nostalgia_latest as item, i}
				{const age = $derived(item.start_year ? 2026 - item.start_year : null)}
				<a
					class="throwback-card"
					href={imdbUrl(item.tconst)}
					target="_blank"
					rel="noreferrer"
				>
					<div class="tb-top mono">
						<span class="tb-year">{item.start_year}</span>
						{#if age}
							<span class="tb-age">{age} yrs old</span>
						{/if}
					</div>
					<span class="serif tb-title">{item.title}</span>
					<div class="tb-bottom">
						<span class="mono tb-rank">0{i + 1}</span>
						<span class="serif tb-score">{fmtRating(item.rating)}</span>
					</div>
				</a>
			{/each}
		</div>
	</div>
{/if}

<style>
	.stat-strip {
		display: grid;
		grid-template-columns: repeat(3, minmax(0, 1fr));
		gap: 0.75rem 1.25rem;
		margin: 0 0 1.1rem;
		padding-bottom: 0.85rem;
		border-bottom: 1px solid var(--rule);
	}

	@media (max-width: 640px) {
		.stat-strip {
			gap: 0.5rem 0.65rem;
		}
	}

	.stat-cell {
		display: flex;
		flex-direction: column;
		gap: 0.2rem;
		min-width: 0;
	}

	.stat-cell dt {
		display: flex;
		align-items: center;
		gap: 0.35rem;
		font-size: 0.68rem;
		letter-spacing: 0.08em;
		text-transform: uppercase;
		color: var(--ink-muted);
		white-space: nowrap;
	}

	.stat-cell dd {
		margin: 0;
		display: flex;
		align-items: baseline;
		gap: 0.4rem;
		font-size: 0.88rem;
		color: var(--ink);
		white-space: nowrap;
	}

	.stat-cell dd strong {
		font-weight: 500;
	}

	.stat-sub {
		font-size: 0.74rem;
		color: var(--ink-muted);
	}

	.stat-accent {
		font-weight: 500;
	}

	.trajectory-wrap {
		margin-bottom: 2rem;
	}

	.traj-svg {
		width: 100%;
		height: auto;
		display: block;
	}

	.legend-bar {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.65rem 1.5rem;
		margin-top: 0.75rem;
		padding-top: 0.75rem;
		border-top: 1px solid var(--rule);
	}

	.throwback-strip {
		padding-top: 1rem;
	}

	.strip-kicker {
		display: block;
		font-size: 0.7rem;
		letter-spacing: 0.12em;
		text-transform: uppercase;
		color: var(--ochre);
		margin-bottom: 0.85rem;
	}

	.throwback-grid {
		display: grid;
		grid-template-columns: repeat(4, minmax(0, 1fr));
		gap: 0.85rem;
	}

	@media (max-width: 860px) {
		.throwback-grid {
			grid-template-columns: repeat(2, minmax(0, 1fr));
			gap: 0.75rem;
		}
	}

	.throwback-card {
		display: flex;
		flex-direction: column;
		gap: 0.45rem;
		padding: 0.95rem 1rem 0.85rem;
		background: linear-gradient(180deg, rgba(224, 163, 67, 0.1) 0%, var(--paper-deep) 62%);
		border: 1px solid var(--rule);
		border-top: 2px solid var(--ochre);
		border-radius: 4px;
		text-decoration: none;
		min-height: 7.4rem;
		transition: border-color 160ms ease, transform 160ms ease;
	}

	@media (hover: hover) {
		.throwback-card:hover {
			border-color: var(--ochre);
			transform: translateY(-2px);
		}
	}

	.tb-top {
		display: flex;
		justify-content: space-between;
		align-items: baseline;
		gap: 0.4rem;
		font-size: 0.68rem;
	}

	.tb-year {
		color: var(--ochre);
		font-weight: 500;
	}

	.tb-age {
		color: var(--ink-faint);
	}

	.tb-title {
		font-size: 1.04rem;
		line-height: 1.22;
		color: var(--ink);
	}

	.tb-bottom {
		margin-top: auto;
		padding-top: 0.45rem;
		display: flex;
		justify-content: space-between;
		align-items: baseline;
	}

	.tb-rank {
		font-size: 0.66rem;
		color: var(--ink-faint);
	}

	.tb-score {
		font-size: 1.4rem;
		font-weight: 500;
		line-height: 1;
		color: var(--ochre);
	}
</style>
