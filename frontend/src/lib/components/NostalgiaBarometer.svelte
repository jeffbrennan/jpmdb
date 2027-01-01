<script lang="ts">
	import { fmtRating, imdbUrl, jpmdb } from '$lib/data';

	type SeriesKey = 'new' | 'nostalgia';

	const years = jpmdb.meta.years;
	const yearly = jpmdb.yearly;

	let hoveredYear = $state<number | null>(null);
	let hoveredSeries = $state<SeriesKey | null>(null);
	let pinnedSeries = $state<SeriesKey | null>(null);

	const activeSeries = $derived(hoveredSeries ?? pinnedSeries);

	const W = 1040;
	const H = 290;
	const PAD = { top: 28, right: 26, bottom: 38, left: 42 };
	const innerW = W - PAD.left - PAD.right;
	const innerH = H - PAD.top - PAD.bottom;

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

	const latest = yearly[yearly.length - 1];

	function togglePin(key: SeriesKey) {
		pinnedSeries = pinnedSeries === key ? null : key;
	}
</script>

<!-- Live Year Readout -->
<div class="nost-readout mono">
	<span class="yr-tag">{activeYear.year}</span>
	<span>
		New releases <strong>{fmtRating(activeYear.new_mean, 2)}</strong>
		({Math.round(activeYear.new_share * 100)}% of watches)
	</span>
	<span class="sep">/</span>
	<span>
		Throwbacks <strong>{fmtRating(activeYear.nostalgia_mean, 2)}</strong>
		({Math.round(activeYear.nostalgia_share * 100)}% of watches)
	</span>
	{#if activeYear.nostalgia_mean !== null && activeYear.new_mean !== null}
		{const diff = $derived(activeYear.nostalgia_mean - activeYear.new_mean)}
		<span
			class="flip-tag"
			style:color={diff >= 0 ? 'var(--ochre)' : 'var(--vermilion)'}
		>
			{diff >= 0 ? `Throwbacks +${diff.toFixed(2)}` : `New +${Math.abs(diff).toFixed(2)}`}
		</span>
	{/if}
</div>

<!-- Single High-Signal Trajectory Chart -->
<div class="trajectory-wrap">
	<svg
		viewBox="0 0 {W} {H}"
		class="traj-svg"
		role="img"
		aria-label="New releases versus throwbacks average score from 2016 to 2026"
		onpointerleave={() => (hoveredYear = null)}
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
			<text x={PAD.left - 10} y={yVal(r) + 3.5} text-anchor="end" class="axis-label">
				{r.toFixed(1)}
			</text>
		{/each}

		<!-- Highlight 2026 flip column -->
		<rect
			x={xYear(years.length - 1) - 24}
			y={PAD.top}
			width="48"
			height={innerH}
			fill="var(--ochre-soft)"
			opacity="0.32"
		/>

		<path
			d={newPath}
			fill="none"
			stroke="var(--vermilion)"
			stroke-width={activeSeries === 'new' ? 3.2 : 2.3}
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
			<!-- svelte-ignore a11y_no_static_element_interactions -->
			<g onpointerenter={() => (hoveredYear = y.year)}>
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
					r={isActive ? 5.5 : 3.8}
					fill="var(--vermilion)"
					stroke="var(--paper)"
					stroke-width="1.5"
					opacity={activeSeries === 'nostalgia' ? 0.16 : 1}
				/>
				<circle
					cx={x}
					cy={yO}
					r={isActive ? 5.5 : 3.8}
					fill="var(--ochre)"
					stroke="var(--paper)"
					stroke-width="1.5"
					opacity={activeSeries === 'new' ? 0.16 : 1}
				/>
				<text
					x={x}
					y={H - PAD.bottom + 20}
					text-anchor="middle"
					class="axis-label"
					fill={isActive ? 'var(--vermilion)' : undefined}
				>
					{y.year}
				</text>
			</g>
		{/each}

		<!-- Direct 2026 callouts -->
		<text
			x={xYear(years.length - 1) - 10}
			y={yVal(latest.nostalgia_mean ?? 7.4) - 12}
			text-anchor="end"
			class="callout-meta"
			fill="var(--ochre)"
			opacity={activeSeries === 'new' ? 0.2 : 1}
		>
			Throwbacks {fmtRating(latest.nostalgia_mean, 2)} (record 17% share)
		</text>
		<text
			x={xYear(years.length - 1) - 10}
			y={yVal(latest.new_mean ?? 6.6) + 18}
			text-anchor="end"
			class="callout-meta"
			fill="var(--vermilion)"
			opacity={activeSeries === 'nostalgia' ? 0.2 : 1}
		>
			New releases {fmtRating(latest.new_mean, 2)}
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
				onpointerenter={() => (hoveredSeries = 'new')}
				onpointerleave={() => (hoveredSeries = null)}
				onclick={() => togglePin('new')}
			>
				<span class="swatch-line" style:background="var(--vermilion)"></span>
				<span>New releases (same or prior year)</span>
			</button>
			<button
				type="button"
				class={[
					'legend-btn',
					activeSeries === 'nostalgia' && 'is-active',
					activeSeries !== null && activeSeries !== 'nostalgia' && 'is-dim'
				]}
				aria-pressed={pinnedSeries === 'nostalgia'}
				onpointerenter={() => (hoveredSeries = 'nostalgia')}
				onpointerleave={() => (hoveredSeries = null)}
				onclick={() => togglePin('nostalgia')}
			>
				<span class="swatch-line" style:background="var(--ochre)"></span>
				<span>Throwbacks (16+ years old)</span>
			</button>
		</div>
		<span class="mono legend-hint">Hover legend to highlight</span>
	</div>
</div>

<!-- Wrapped Highlight Strip: Favorite 2026 Throwbacks -->
{#if jpmdb.meta.top_nostalgia_latest.length > 0}
	<div class="throwback-strip">
		<span class="mono strip-kicker">Your top 2026 throwbacks</span>
		<div class="throwback-grid">
			{#each jpmdb.meta.top_nostalgia_latest as item}
				<a
					class="throwback-card"
					href={imdbUrl(item.tconst)}
					target="_blank"
					rel="noreferrer"
				>
					<span class="mono tb-year">{item.start_year}</span>
					<span class="serif tb-title">{item.title}</span>
					<span class="mono tb-score">{fmtRating(item.rating)}</span>
				</a>
			{/each}
		</div>
	</div>
{/if}

<style>
	.nost-readout {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		gap: 0.4rem 0.9rem;
		font-size: 0.78rem;
		color: var(--ink-muted);
		padding-bottom: 0.75rem;
		margin-bottom: 1.1rem;
		border-bottom: 1px solid var(--rule);
	}

	.nost-readout strong {
		color: var(--ink);
		font-weight: 500;
	}

	.yr-tag {
		color: var(--vermilion);
		font-weight: 600;
	}

	.sep {
		color: var(--ink-faint);
	}

	.flip-tag {
		margin-left: auto;
		font-weight: 600;
	}

	@media (max-width: 720px) {
		.flip-tag {
			margin-left: 0;
		}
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
		justify-content: space-between;
		align-items: center;
		gap: 0.65rem 1.5rem;
		margin-top: 0.75rem;
		padding-top: 0.75rem;
		border-top: 1px solid var(--rule);
	}

	.throwback-strip {
		padding-top: 1.25rem;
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
		gap: 0.9rem;
	}

	@media (max-width: 860px) {
		.throwback-grid {
			grid-template-columns: repeat(2, minmax(0, 1fr));
		}
	}

	@media (max-width: 480px) {
		.throwback-grid {
			grid-template-columns: 1fr;
		}
	}

	.throwback-card {
		display: flex;
		flex-direction: column;
		gap: 0.3rem;
		padding: 0.9rem 1rem;
		background: var(--paper-deep);
		border: 1px solid var(--rule);
		border-top: 2px solid var(--ochre);
		text-decoration: none;
		transition: border-color 160ms ease, transform 160ms ease;
	}

	.throwback-card:hover {
		border-color: var(--ochre);
		transform: translateY(-2px);
	}

	.tb-year {
		font-size: 0.7rem;
		color: var(--ink-muted);
	}

	.tb-title {
		font-size: 1.02rem;
		line-height: 1.25;
		color: var(--ink);
	}

	.tb-score {
		margin-top: auto;
		padding-top: 0.35rem;
		font-size: 0.82rem;
		font-weight: 600;
		color: var(--ochre);
	}
</style>
