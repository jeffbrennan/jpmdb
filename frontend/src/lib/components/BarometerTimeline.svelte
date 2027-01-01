<script lang="ts">
	import { fmtDiff, fmtRating, imdbUrl, jpmdb } from '$lib/data';
	import type { WatchEntry } from '$lib/types';

	type ColorLens = 'format' | 'age' | 'diff';
	type YearScope = 'all' | number;

	let selectedYear = $state<YearScope>('all');
	let colorLens = $state<ColorLens>('format');
	let hoveredIdx = $state<number | null>(null);
	let hoveredLegend = $state<string | null>(null);
	let pinnedLegend = $state<string | null>(null);

	const activeLegend = $derived(hoveredLegend ?? pinnedLegend);

	const W = 1040;
	const H = 390;
	const PAD = { top: 28, right: 20, bottom: 44, left: 38 };
	const innerW = W - PAD.left - PAD.right;
	const innerH = H - PAD.top - PAD.bottom;

	const visibleEntries = $derived(
		selectedYear === 'all'
			? jpmdb.entries
			: jpmdb.entries.filter((e) => e.watched_year === selectedYear)
	);

	const xScale = $derived.by(() => {
		const n = Math.max(1, visibleEntries.length - 1);
		return (localIdx: number) => PAD.left + (localIdx / n) * innerW;
	});

	function yScale(rating: number): number {
		const clamped = Math.max(0, Math.min(10, rating));
		return PAD.top + ((10 - clamped) / 10) * innerH;
	}

	function entryBucketKey(entry: WatchEntry, lens: ColorLens): string {
		if (lens === 'format') {
			if (entry.format === 'TV' || entry.format === 'Miniseries') return 'TV';
			if (entry.format === 'Short') return 'Short';
			if (entry.format === 'Special') return 'Special';
			return 'Film';
		}
		if (lens === 'age') {
			return entry.age_bucket;
		}
		if (entry.imdb_diff === null) return 'Same';
		if (entry.imdb_diff >= 1.0) return 'Warmer';
		if (entry.imdb_diff <= -1.0) return 'Harsher';
		return 'Same';
	}

	function entryColor(entry: WatchEntry, lens: ColorLens): string {
		const key = entryBucketKey(entry, lens);
		if (lens === 'format') {
			if (key === 'TV') return 'var(--cobalt)';
			if (key === 'Short') return 'var(--ochre)';
			if (key === 'Special') return 'var(--sage)';
			return 'var(--vermilion)';
		}
		if (lens === 'age') {
			if (key === 'New Release') return 'var(--vermilion)';
			if (key === 'Recent') return 'var(--cobalt)';
			if (key === 'Catalog') return 'var(--sage)';
			if (key === 'Nostalgia') return 'var(--ochre)';
			return 'var(--ink-faint)';
		}
		if (key === 'Warmer') return 'var(--vermilion)';
		if (key === 'Harsher') return 'var(--cobalt)';
		return 'var(--ink-muted)';
	}

	const legendItems = $derived.by(() => {
		if (colorLens === 'format') {
			return [
				{ key: 'Film', label: 'Movies', color: 'var(--vermilion)' },
				{ key: 'TV', label: 'TV', color: 'var(--cobalt)' },
				{ key: 'Short', label: 'Shorts', color: 'var(--ochre)' },
				{ key: 'Special', label: 'Specials', color: 'var(--sage)' }
			];
		}
		if (colorLens === 'age') {
			return [
				{ key: 'New Release', label: 'New releases (≤1 yr)', color: 'var(--vermilion)' },
				{ key: 'Recent', label: 'Recent (2–5 yrs)', color: 'var(--cobalt)' },
				{ key: 'Catalog', label: 'Older (6–15 yrs)', color: 'var(--sage)' },
				{ key: 'Nostalgia', label: 'Throwbacks (16+ yrs)', color: 'var(--ochre)' }
			];
		}
		return [
			{ key: 'Warmer', label: 'You liked more (+1.0+)', color: 'var(--vermilion)' },
			{ key: 'Same', label: 'About the same', color: 'var(--ink-muted)' },
			{ key: 'Harsher', label: 'You liked less (−1.0−)', color: 'var(--cobalt)' }
		];
	});

	// Responsive trendline path (uses tighter local Gaussian curve per year or 11-year wave)
	const trendPath = $derived.by(() => {
		if (visibleEntries.length === 0) return '';
		const step = visibleEntries.length > 500 ? 2 : 1;
		const pts: string[] = [];
		for (let i = 0; i < visibleEntries.length; i += step) {
			const e = visibleEntries[i];
			const val = selectedYear === 'all' ? e.trend_micro : e.trend_year;
			pts.push(`${i === 0 ? 'M' : 'L'}${xScale(i).toFixed(1)},${yScale(val).toFixed(1)}`);
		}
		const lastIdx = visibleEntries.length - 1;
		if (lastIdx % step !== 0) {
			const last = visibleEntries[lastIdx];
			const val = selectedYear === 'all' ? last.trend_micro : last.trend_year;
			pts.push(`L${xScale(lastIdx).toFixed(1)},${yScale(val).toFixed(1)}`);
		}
		return pts.join(' ');
	});

	// Year boundaries & spans for the 11-year view
	const yearSpans = $derived.by(() => {
		if (selectedYear !== 'all') return [];
		const spans: {
			year: number;
			startX: number;
			endX: number;
			midX: number;
			avg: number;
		}[] = [];
		let cursor = 0;
		for (const y of jpmdb.yearly) {
			const startX = xScale(cursor);
			const endX = xScale(cursor + y.count - 1);
			spans.push({
				year: y.year,
				startX,
				endX,
				midX: (startX + endX) / 2,
				avg: y.mean
			});
			cursor += y.count;
		}
		return spans;
	});

	// Single-year high/low callouts
	const yearAnnotations = $derived.by(() => {
		if (selectedYear === 'all' || visibleEntries.length === 0) return [];
		let peakIdx = 0;
		let lowIdx = 0;
		for (let i = 1; i < visibleEntries.length; i++) {
			if (visibleEntries[i].rating > visibleEntries[peakIdx].rating) peakIdx = i;
			if (visibleEntries[i].rating < visibleEntries[lowIdx].rating) lowIdx = i;
		}
		return [
			{ idx: peakIdx, entry: visibleEntries[peakIdx], kind: 'high' as const },
			{ idx: lowIdx, entry: visibleEntries[lowIdx], kind: 'low' as const }
		];
	});

	const activeSummary = $derived(
		selectedYear === 'all'
			? null
			: (jpmdb.yearly.find((y) => y.year === selectedYear) ?? null)
	);

	const activeEntry = $derived(hoveredIdx !== null ? visibleEntries[hoveredIdx] ?? null : null);

	let svgEl = $state<SVGSVGElement | null>(null);

	function handlePointerMove(event: PointerEvent) {
		if (!svgEl || visibleEntries.length === 0) return;
		const rect = svgEl.getBoundingClientRect();
		const relX = ((event.clientX - rect.left) / rect.width) * W;
		const relY = ((event.clientY - rect.top) / rect.height) * H;
		const t = Math.max(0, Math.min(1, (relX - PAD.left) / innerW));
		const approx = Math.round(t * (visibleEntries.length - 1));
		const windowRadius = selectedYear === 'all' ? 14 : 6;
		const lo = Math.max(0, approx - windowRadius);
		const hi = Math.min(visibleEntries.length - 1, approx + windowRadius);

		let bestIdx = approx;
		let bestDist = Infinity;
		for (let i = lo; i <= hi; i++) {
			const e = visibleEntries[i];
			if (activeLegend && entryBucketKey(e, colorLens) !== activeLegend) continue;
			const dx = xScale(i) - relX;
			const dy = yScale(e.rating) - relY;
			const d = dx * dx + dy * dy * 0.45;
			if (d < bestDist) {
				bestDist = d;
				bestIdx = i;
			}
		}
		hoveredIdx = bestIdx;
	}

	function handlePointerLeave() {
		hoveredIdx = null;
	}

	function setLens(next: ColorLens) {
		colorLens = next;
		hoveredLegend = null;
		pinnedLegend = null;
	}

	function togglePin(key: string) {
		pinnedLegend = pinnedLegend === key ? null : key;
	}

	const hoveredLocalIdx = $derived(hoveredIdx ?? -1);
	const dotRadius = $derived(selectedYear === 'all' ? 2.15 : 3.7);
</script>

<div class="timeline-wrap">
	<!-- Controls -->
	<div class="control-strip">
		<div class="tab-group" role="group" aria-label="Year">
			<span class="tab-label">Year</span>
			<button
				class="tab-btn"
				aria-pressed={selectedYear === 'all'}
				onclick={() => {
					selectedYear = 'all';
					hoveredIdx = null;
				}}
			>
				All 11 yrs
			</button>
			{#each jpmdb.meta.years as yr}
				<button
					class={['tab-btn', yr === jpmdb.meta.latest_year && 'year-latest']}
					aria-pressed={selectedYear === yr}
					onclick={() => {
						selectedYear = yr;
						hoveredIdx = null;
					}}
				>
					{yr}
				</button>
			{/each}
		</div>

		<div class="tab-group" role="group" aria-label="Color by">
			<span class="tab-label">Color</span>
			<button class="tab-btn" aria-pressed={colorLens === 'format'} onclick={() => setLens('format')}>
				Type
			</button>
			<button class="tab-btn" aria-pressed={colorLens === 'age'} onclick={() => setLens('age')}>
				Release era
			</button>
			<button class="tab-btn" aria-pressed={colorLens === 'diff'} onclick={() => setLens('diff')}>
				vs. IMDb
			</button>
		</div>
	</div>

	<!-- Live Readout Bar -->
	<div class="readout" aria-live="polite">
		{#if activeEntry}
			<div class="readout-main">
				<span class="mono readout-idx">
					{activeEntry.watched_year} · #{activeEntry.watched_order}
				</span>
				<a
					class="serif readout-title"
					href={imdbUrl(activeEntry.tconst)}
					target="_blank"
					rel="noreferrer"
				>
					{activeEntry.title}
				</a>
				{#if activeEntry.start_year}
					<span class="mono readout-meta">({activeEntry.start_year})</span>
				{/if}
				<span class="mono readout-meta">
					{activeEntry.format === 'Film' ? 'Movie' : activeEntry.format}
					{#if activeEntry.genres.length > 0}
						· {activeEntry.genres.slice(0, 2).join(', ')}
					{/if}
				</span>
			</div>
			<div class="readout-scores mono">
				<span class="score-pill">You <strong>{fmtRating(activeEntry.rating)}</strong></span>
				{#if activeEntry.imdb !== null}
					<span class="score-muted">
						IMDb{activeEntry.imdb_is_season && activeEntry.season ? ` S${activeEntry.season}` : ''}
						{fmtRating(activeEntry.imdb)}
					</span>
					<span
						class="score-diff"
						style:color={activeEntry.imdb_diff !== null && activeEntry.imdb_diff >= 0.5
							? 'var(--vermilion)'
							: activeEntry.imdb_diff !== null && activeEntry.imdb_diff <= -0.5
								? 'var(--cobalt)'
								: 'var(--ink-muted)'}
					>
						{fmtDiff(activeEntry.imdb_diff)}
					</span>
				{/if}
			</div>
		{:else if activeSummary}
			<div class="readout-main">
				<span class="mono readout-idx">{activeSummary.year}</span>
				<span class="serif readout-title">
					{activeSummary.count} watches · {fmtRating(activeSummary.mean, 2)} avg
				</span>
				<span class="mono readout-meta">
					Best: {activeSummary.peak.title} ({fmtRating(activeSummary.peak.rating)}) · Lowest: {activeSummary.trough.title} ({fmtRating(activeSummary.trough.rating)})
				</span>
			</div>
			<span class="mono readout-hint">Hover chart to inspect</span>
		{:else}
			<div class="readout-main">
				<span class="mono readout-idx">2016–2026</span>
				<span class="serif readout-title">
					{jpmdb.meta.total_watches.toLocaleString()} watches in order · {fmtRating(jpmdb.meta.overall_mean, 2)} avg
				</span>
				<span class="mono readout-meta">
					High: 2017 ({fmtRating(7.69, 2)}) · Low: 2026 ({fmtRating(6.75, 2)})
				</span>
			</div>
			<span class="mono readout-hint">Click any year to zoom in</span>
		{/if}
	</div>

	<!-- Primary SVG Timeline -->
	<div class="chart-stage">
		<svg
			bind:this={svgEl}
			viewBox="0 0 {W} {H}"
			class="timeline-svg"
			role="img"
			aria-label="Your ratings in watch order from 2016 to 2026"
			onpointermove={handlePointerMove}
			onpointerleave={handlePointerLeave}
		>
			<!-- Horizontal gridlines -->
			{#each [0, 2, 4, 6, 8, 10] as tick}
				<line
					x1={PAD.left}
					x2={W - PAD.right}
					y1={yScale(tick)}
					y2={yScale(tick)}
					stroke="var(--rule)"
					stroke-width="1"
					stroke-dasharray={tick === 0 ? undefined : '2 4'}
				/>
				<text x={PAD.left - 10} y={yScale(tick) + 3.5} text-anchor="end" class="axis-label">
					{tick}
				</text>
			{/each}

			<!-- Overall average reference line -->
			<line
				x1={PAD.left}
				x2={W - PAD.right}
				y1={yScale(jpmdb.meta.overall_mean)}
				y2={yScale(jpmdb.meta.overall_mean)}
				stroke="var(--ink-faint)"
				stroke-width="1"
				stroke-dasharray="5 5"
			/>
			<text
				x={W - PAD.right - 2}
				y={yScale(jpmdb.meta.overall_mean) - 6}
				text-anchor="end"
				class="axis-label-faint"
			>
				11-yr avg {fmtRating(jpmdb.meta.overall_mean, 2)}
			</text>

			<!-- Year divider hairlines + interactive year labels -->
			{#if selectedYear === 'all'}
				{#each yearSpans as span, i}
					{#if i > 0}
						<line
							x1={span.startX}
							x2={span.startX}
							y1={PAD.top}
							y2={H - PAD.bottom}
							stroke="var(--rule)"
							stroke-width="1"
						/>
					{/if}
					{#if span.year === jpmdb.meta.latest_year}
						<rect
							x={span.startX}
							y={PAD.top}
							width={Math.max(0, W - PAD.right - span.startX)}
							height={innerH}
							fill="var(--vermilion-soft)"
							opacity="0.22"
						/>
					{/if}
					<!-- svelte-ignore a11y_click_events_have_key_events -->
					<!-- svelte-ignore a11y_no_static_element_interactions -->
					<g
						class="year-axis-btn"
						onclick={() => {
							selectedYear = span.year;
							hoveredIdx = null;
						}}
					>
						<text
							x={span.midX}
							y={H - PAD.bottom + 18}
							text-anchor="middle"
							class="axis-label"
							fill={span.year === jpmdb.meta.latest_year ? 'var(--vermilion)' : undefined}
						>
							{span.year}
						</text>
						<text
							x={span.midX}
							y={H - PAD.bottom + 31}
							text-anchor="middle"
							class="axis-label-faint"
						>
							{fmtRating(span.avg, 2)}
						</text>
					</g>
				{/each}
			{:else}
				{#each ['Early', 'Spring', 'Midyear', 'Autumn', 'Late'] as phase, idx}
					{const px = $derived(PAD.left + (idx / 4) * innerW)}
					<text
						x={px}
						y={H - PAD.bottom + 20}
						text-anchor={idx === 0 ? 'start' : idx === 4 ? 'end' : 'middle'}
						class="axis-label"
					>
						{phase} {selectedYear}
					</text>
				{/each}
			{/if}

			<!-- Individual watch dots with interactive legend spotlighting -->
			<g>
				{#each visibleEntries as entry, i (entry.id)}
					{const matches = $derived(!activeLegend || entryBucketKey(entry, colorLens) === activeLegend)}
					<circle
						cx={xScale(i)}
						cy={yScale(entry.rating)}
						r={activeLegend && matches ? dotRadius + 0.9 : dotRadius}
						fill={entryColor(entry, colorLens)}
						opacity={activeLegend
							? matches
								? 0.95
								: 0.08
							: selectedYear === 'all'
								? 0.45
								: 0.78}
					/>
				{/each}
			</g>

			<!-- Responsive local trendline -->
			{#key `${selectedYear}-${visibleEntries.length}`}
				<path
					d={trendPath}
					fill="none"
					stroke="var(--paper)"
					stroke-width="5"
					stroke-linecap="round"
					stroke-linejoin="round"
					opacity={activeLegend ? 0.25 : 0.75}
				/>
				<path
					d={trendPath}
					fill="none"
					stroke="var(--vermilion)"
					stroke-width="2.4"
					stroke-linecap="round"
					stroke-linejoin="round"
					class="draw-line"
					style="--path-len: 2600"
					opacity={activeLegend ? 0.28 : 1}
				/>
			{/key}

			<!-- Clean focal callouts -->
			{#if selectedYear === 'all' && yearSpans.length > 0}
				{const y2017 = $derived(yearSpans.find((s) => s.year === 2017))}
				{const y2026 = $derived(yearSpans.find((s) => s.year === 2026))}
				{#if y2017}
					<g pointer-events="none">
						<line
							x1={y2017.midX}
							x2={y2017.midX}
							y1={PAD.top + 14}
							y2={yScale(y2017.avg) - 10}
							stroke="var(--rule-strong)"
							stroke-width="1"
						/>
						<text x={y2017.midX} y={PAD.top + 9} text-anchor="middle" class="callout-meta">
							Best year · 7.69
						</text>
					</g>
				{/if}
				{#if y2026}
					<g pointer-events="none">
						<text
							x={W - PAD.right - 2}
							y={PAD.top + 9}
							text-anchor="end"
							class="callout-meta"
							fill="var(--vermilion)"
						>
							2026 · 6.75 low
						</text>
					</g>
				{/if}
			{:else}
				{#each yearAnnotations as ann}
					{const ax = $derived(xScale(ann.idx))}
					{const ay = $derived(yScale(ann.entry.rating))}
					{const alignEnd = $derived(ax > W * 0.72)}
					<g pointer-events="none">
						<circle
							cx={ax}
							cy={ay}
							r="6"
							fill="none"
							stroke="var(--ink)"
							stroke-width="1.4"
						/>
						<text
							x={alignEnd ? ax - 10 : ax + 10}
							y={ann.kind === 'high' ? ay + 4 : ay - 2}
							text-anchor={alignEnd ? 'end' : 'start'}
							class="callout-label"
						>
							{ann.entry.title} ({fmtRating(ann.entry.rating)})
						</text>
					</g>
				{/each}
			{/if}

			<!-- Scrubbing hairline reticle -->
			{#if activeEntry && hoveredLocalIdx >= 0}
				{const hx = $derived(xScale(hoveredLocalIdx))}
				{const hy = $derived(yScale(activeEntry.rating))}
				<g pointer-events="none">
					<line
						x1={hx}
						x2={hx}
						y1={PAD.top}
						y2={H - PAD.bottom}
						stroke="var(--ink-faint)"
						stroke-width="1"
					/>
					<circle
						cx={hx}
						cy={hy}
						r="6"
						fill={entryColor(activeEntry, colorLens)}
						stroke="var(--paper)"
						stroke-width="2"
					/>
				</g>
			{/if}
		</svg>
	</div>

	<!-- Interactive Hover-to-Highlight Legend -->
	<div class="legend-bar">
		<div class="legend" role="group" aria-label="Highlight category">
			{#each legendItems as item}
				<button
					type="button"
					class={[
						'legend-btn',
						activeLegend === item.key && 'is-active',
						activeLegend !== null && activeLegend !== item.key && 'is-dim'
					]}
					aria-pressed={pinnedLegend === item.key}
					onpointerenter={() => (hoveredLegend = item.key)}
					onpointerleave={() => (hoveredLegend = null)}
					onclick={() => togglePin(item.key)}
				>
					<span class="swatch" style:background={item.color}></span>
					<span>{item.label}</span>
				</button>
			{/each}
		</div>

		<div class="legend">
			<span class="legend-item">
				<span class="swatch-line" style:background="var(--vermilion)"></span>
				<span>Trend</span>
			</span>
			<span class="legend-hint">Hover legend to highlight</span>
		</div>
	</div>
</div>

<style>
	.timeline-wrap {
		width: 100%;
	}

	.year-latest {
		color: var(--vermilion);
	}

	.readout {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		justify-content: space-between;
		gap: 0.4rem 1.25rem;
		min-height: 2.15rem;
		padding-bottom: 0.65rem;
	}

	.readout-main {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		gap: 0.35rem 0.75rem;
	}

	.readout-idx {
		font-size: 0.74rem;
		color: var(--vermilion);
	}

	.readout-title {
		font-size: 1.08rem;
		font-weight: 500;
		color: var(--ink);
	}

	.readout-meta {
		font-size: 0.75rem;
		color: var(--ink-muted);
	}

	.readout-hint {
		font-size: 0.68rem;
		letter-spacing: 0.06em;
		text-transform: uppercase;
		color: var(--ink-faint);
	}

	.readout-scores {
		display: flex;
		align-items: baseline;
		gap: 0.75rem;
		font-size: 0.78rem;
	}

	.score-pill strong {
		color: var(--ink);
		font-size: 0.92rem;
	}

	.score-muted {
		color: var(--ink-muted);
	}

	.score-diff {
		font-weight: 600;
	}

	.chart-stage {
		width: 100%;
		position: relative;
	}

	.timeline-svg {
		width: 100%;
		height: auto;
		display: block;
		cursor: crosshair;
		touch-action: pan-y;
	}

	.year-axis-btn {
		cursor: pointer;
	}

	.year-axis-btn:hover text {
		fill: var(--vermilion);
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
</style>
