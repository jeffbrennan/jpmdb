<script lang="ts">
	import {
		diffColor,
		eraColor,
		fmtRating,
		fmtSigned,
		formatColor,
		imdbUrl,
		jpmdb,
		smoothPath
	} from '$lib/data';
	import type { WatchEntry } from '$lib/types';

	type ColorLens = 'format' | 'era' | 'imdb';

	let selectedYear = $state<number | 'all'>('all');
	let colorLens = $state<ColorLens>('format');
	let hovered = $state<WatchEntry | null>(null);
	let pinned = $state<WatchEntry | null>(null);

	const W = 1120;
	const H = 430;
	const PAD = { top: 34, right: 24, bottom: 44, left: 42 };
	const innerW = W - PAD.left - PAD.right;
	const innerH = H - PAD.top - PAD.bottom;

	const visibleEntries = $derived(
		selectedYear === 'all'
			? jpmdb.entries
			: jpmdb.entries.filter((e) => e.watched_year === selectedYear)
	);

	const activeSummary = $derived(
		selectedYear === 'all' ? null : jpmdb.yearly.find((y) => y.year === selectedYear) ?? null
	);

	const activeEntry = $derived(hovered ?? pinned);

	const xScale = $derived.by(() => {
		const n = Math.max(1, visibleEntries.length - 1);
		return (localIdx: number) => PAD.left + (localIdx / n) * innerW;
	});

	function yScale(rating: number): number {
		return PAD.top + ((10 - rating) / 10) * innerH;
	}

	// Year boundary guides in "all" mode
	const yearSpans = $derived.by(() => {
		if (selectedYear !== 'all') return [];
		const map = new Map<number, { start: number; end: number; count: number }>();
		visibleEntries.forEach((e, i) => {
			const cur = map.get(e.watched_year);
			if (!cur) {
				map.set(e.watched_year, { start: i, end: i, count: 1 });
			} else {
				cur.end = i;
				cur.count += 1;
			}
		});
		return [...map.entries()].map(([year, span]) => {
			const summary = jpmdb.yearly.find((y) => y.year === year)!;
			return {
				year,
				xStart: xScale(span.start),
				xMid: xScale((span.start + span.end) / 2),
				xEnd: xScale(span.end),
				mean: summary.mean,
				count: span.count
			};
		});
	});

	// Rolling IQR band polygon
	const iqrBandPath = $derived.by(() => {
		const entries = visibleEntries;
		if (entries.length < 4) return '';
		const step = selectedYear === 'all' ? 6 : 1;
		const upper: [number, number][] = [];
		const lower: [number, number][] = [];
		for (let i = 0; i < entries.length; i += step) {
			const e = entries[i];
			const x = xScale(i);
			upper.push([x, yScale(e.rolling_p75)]);
			lower.push([x, yScale(e.rolling_p25)]);
		}
		if ((entries.length - 1) % step !== 0) {
			const last = entries[entries.length - 1];
			const x = xScale(entries.length - 1);
			upper.push([x, yScale(last.rolling_p75)]);
			lower.push([x, yScale(last.rolling_p25)]);
		}
		const topStr = upper.map(([x, y], i) => `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`).join(' ');
		const botStr = lower
			.reverse()
			.map(([x, y]) => `L ${x.toFixed(1)} ${y.toFixed(1)}`)
			.join(' ');
		return `${topStr} ${botStr} Z`;
	});

	// Smoothed LOWESS curves
	const microCurvePath = $derived.by(() => {
		const entries = visibleEntries;
		const step = selectedYear === 'all' ? 5 : 2;
		const pts: [number, number][] = [];
		for (let i = 0; i < entries.length; i += step) {
			const e = entries[i];
			const val = selectedYear === 'all' ? e.trend_micro : e.trend_year;
			pts.push([xScale(i), yScale(val)]);
		}
		const last = entries[entries.length - 1];
		if (last) {
			pts.push([
				xScale(entries.length - 1),
				yScale(selectedYear === 'all' ? last.trend_micro : last.trend_year)
			]);
		}
		return smoothPath(pts, 0.18);
	});

	const macroCurvePath = $derived.by(() => {
		if (selectedYear !== 'all') return '';
		const entries = visibleEntries;
		const step = 12;
		const pts: [number, number][] = [];
		for (let i = 0; i < entries.length; i += step) {
			pts.push([xScale(i), yScale(entries[i].trend_macro)]);
		}
		const last = entries[entries.length - 1];
		if (last) pts.push([xScale(entries.length - 1), yScale(last.trend_macro)]);
		return smoothPath(pts, 0.2);
	});

	// Single-year notable peak & trough callouts
	const yearAnnotations = $derived.by(() => {
		if (selectedYear === 'all' || visibleEntries.length === 0) return [];
		let peakIdx = 0;
		let troughIdx = 0;
		visibleEntries.forEach((e, i) => {
			if (
				e.rating > visibleEntries[peakIdx].rating ||
				(e.rating === visibleEntries[peakIdx].rating &&
					(e.votes ?? 0) > (visibleEntries[peakIdx].votes ?? 0))
			) {
				peakIdx = i;
			}
			if (
				e.rating < visibleEntries[troughIdx].rating ||
				(e.rating === visibleEntries[troughIdx].rating &&
					(e.votes ?? 0) > (visibleEntries[troughIdx].votes ?? 0))
			) {
				troughIdx = i;
			}
		});
		return [
			{ kind: 'peak' as const, idx: peakIdx, entry: visibleEntries[peakIdx] },
			{ kind: 'trough' as const, idx: troughIdx, entry: visibleEntries[troughIdx] }
		];
	});

	function dotColor(e: WatchEntry): string {
		if (colorLens === 'format') return formatColor(e.format);
		if (colorLens === 'era') return eraColor(e.age_bucket);
		return diffColor(e.imdb_diff);
	}

	function handlePointerMove(event: PointerEvent) {
		const svg = event.currentTarget as SVGSVGElement;
		const rect = svg.getBoundingClientRect();
		const relX = ((event.clientX - rect.left) / rect.width) * W;
		const relY = ((event.clientY - rect.top) / rect.height) * H;
		if (relX < PAD.left - 8 || relX > W - PAD.right + 8) {
			hovered = null;
			return;
		}

		const n = visibleEntries.length;
		if (n === 0) return;

		const approxIdx = Math.round(((relX - PAD.left) / innerW) * (n - 1));
		const windowRadius = selectedYear === 'all' ? 14 : 6;
		const start = Math.max(0, approxIdx - windowRadius);
		const end = Math.min(n - 1, approxIdx + windowRadius);

		let best: WatchEntry = visibleEntries[Math.max(0, Math.min(n - 1, approxIdx))];
		let bestDist = Infinity;
		for (let i = start; i <= end; i++) {
			const e = visibleEntries[i];
			const dx = xScale(i) - relX;
			const dy = yScale(e.rating) - relY;
			// Weight x slightly more so horizontal scrubbing feels fluid
			const dist = dx * dx * 1.4 + dy * dy;
			if (dist < bestDist) {
				bestDist = dist;
				best = e;
			}
		}
		hovered = best;
	}

	function handlePointerLeave() {
		hovered = null;
	}

	function handleClick() {
		if (hovered) {
			pinned = pinned?.id === hovered.id ? null : hovered;
		}
	}

	const hoveredLocalIdx = $derived(
		activeEntry ? visibleEntries.findIndex((e) => e.id === activeEntry.id) : -1
	);

	const yTicks = [0, 2, 4, 6, 8, 10];
</script>

<div class="barometer">
	<div class="control-strip">
		<div class="tab-group" role="group" aria-label="Time span">
			<span class="tab-label">Span</span>
			<button
				class="tab-btn"
				aria-pressed={selectedYear === 'all'}
				onclick={() => {
					selectedYear = 'all';
					pinned = null;
				}}
			>
				2016–2026
			</button>
			{#each jpmdb.meta.years as yr}
				<button
					class={["tab-btn", yr === jpmdb.meta.latest_year && "year-latest"]}
					aria-pressed={selectedYear === yr}
					onclick={() => {
						selectedYear = yr;
						pinned = null;
					}}
				>
					{yr}
				</button>
			{/each}
		</div>

		<div class="tab-group" role="group" aria-label="Color lens">
			<span class="tab-label">Color</span>
			<button
				class="tab-btn"
				aria-pressed={colorLens === 'format'}
				onclick={() => (colorLens = 'format')}
			>
				Medium
			</button>
			<button
				class="tab-btn"
				aria-pressed={colorLens === 'era'}
				onclick={() => (colorLens = 'era')}
			>
				Era
			</button>
			<button
				class="tab-btn"
				aria-pressed={colorLens === 'imdb'}
				onclick={() => (colorLens = 'imdb')}
			>
				vs IMDb
			</button>
		</div>
	</div>

	<!-- Fixed-height archival readout strip -->
	<div class="readout" aria-live="polite">
		{#if activeEntry}
			<div class="readout-main">
				<span class="mono readout-id">{activeEntry.id}</span>
				<a
					class="serif readout-title"
					href={imdbUrl(activeEntry.tconst)}
					target="_blank"
					rel="noreferrer"
				>
					{activeEntry.title}
				</a>
				<span class="mono readout-meta">
					{activeEntry.start_year ?? '—'} · {activeEntry.format}
					{#if activeEntry.genres.length > 0}
						· {activeEntry.genres.slice(0, 2).join(', ')}
					{/if}
				</span>
			</div>
			<div class="readout-scores mono">
				<span class="score-juan">{fmtRating(activeEntry.rating)}</span>
				<span class="score-sep">/10</span>
				{#if activeEntry.imdb != null}
					<span class="score-imdb">IMDb {fmtRating(activeEntry.imdb)}</span>
					<span
						class="score-diff"
						style:color={diffColor(activeEntry.imdb_diff)}
					>
						({fmtSigned(activeEntry.imdb_diff)})
					</span>
				{/if}
			</div>
		{:else if activeSummary}
			<div class="readout-main">
				<span class="mono readout-id">{activeSummary.year}</span>
				<span class="serif readout-title">
					{activeSummary.count} entries · mean {fmtRating(activeSummary.mean, 2)} · median {fmtRating(activeSummary.median, 1)}
				</span>
				<span class="mono readout-meta">
					Peak: {activeSummary.peak.title} ({fmtRating(activeSummary.peak.rating)}) · Low: {activeSummary.trough.title} ({fmtRating(activeSummary.trough.rating)})
				</span>
			</div>
			<div class="readout-hint mono">Scrub to inspect</div>
		{:else}
			<div class="readout-main">
				<span class="mono readout-id">2016–2026</span>
				<span class="serif readout-title">
					{jpmdb.meta.total_watches.toLocaleString()} watches in exact order · decade mean {fmtRating(jpmdb.meta.overall_mean, 2)}
				</span>
				<span class="mono readout-meta">
					2017 high 7.69 → 2026 low 6.75 · Click any year to zoom
				</span>
			</div>
			<div class="readout-hint mono">Scrub to inspect</div>
		{/if}
	</div>

	<div class="svg-frame">
		<!-- svelte-ignore a11y_click_events_have_key_events -->
		<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
		<svg
			viewBox="0 0 {W} {H}"
			class="barometer-svg"
			role="img"
			aria-label="Chronological rating barometer from 2016 to 2026"
			onpointermove={handlePointerMove}
			onpointerleave={handlePointerLeave}
			onclick={handleClick}
		>
			<!-- Subtle horizontal gridlines -->
			{#each yTicks as tick}
				<line
					x1={PAD.left}
					x2={W - PAD.right}
					y1={yScale(tick)}
					y2={yScale(tick)}
					stroke="var(--rule)"
					stroke-dasharray={tick === 7 ? 'none' : '2 4'}
				/>
				<text
					x={PAD.left - 10}
					y={yScale(tick) + 3.5}
					text-anchor="end"
					class="axis-label"
				>
					{tick}
				</text>
			{/each}

			<!-- Decade mean reference rule -->
			<line
				x1={PAD.left}
				x2={W - PAD.right}
				y1={yScale(jpmdb.meta.overall_mean)}
				y2={yScale(jpmdb.meta.overall_mean)}
				stroke="var(--ink-faint)"
				stroke-width="1"
				stroke-dasharray="4 4"
			/>
			<text
				x={W - PAD.right}
				y={yScale(jpmdb.meta.overall_mean) - 5}
				text-anchor="end"
				class="axis-label-faint"
			>
				decade mean {fmtRating(jpmdb.meta.overall_mean, 2)}
			</text>

			<!-- Year divider hairlines + interactive year column labels -->
			{#if selectedYear === 'all'}
				{#each yearSpans as span, idx}
					{#if idx > 0}
						<line
							x1={span.xStart}
							x2={span.xStart}
							y1={PAD.top}
							y2={H - PAD.bottom}
							stroke="var(--rule)"
						/>
					{/if}
					{#if span.year === jpmdb.meta.latest_year}
						<rect
							x={span.xStart}
							y={PAD.top}
							width={W - PAD.right - span.xStart}
							height={innerH}
							fill="var(--vermilion-soft)"
							opacity="0.28"
						/>
					{/if}
					<!-- svelte-ignore a11y_click_events_have_key_events -->
					<!-- svelte-ignore a11y_no_static_element_interactions -->
					<g
						class="year-tick"
						onclick={(ev) => {
							ev.stopPropagation();
							selectedYear = span.year;
							pinned = null;
						}}
					>
						<text
							x={span.xMid}
							y={H - PAD.bottom + 20}
							text-anchor="middle"
							class="axis-label"
							style:fill={span.year === jpmdb.meta.latest_year
								? 'var(--vermilion)'
								: 'var(--ink-muted)'}
							style:font-weight={span.year === jpmdb.meta.latest_year ? '600' : '400'}
						>
							{span.year}
						</text>
						<text
							x={span.xMid}
							y={H - PAD.bottom + 34}
							text-anchor="middle"
							class="axis-label-faint"
						>
							{fmtRating(span.mean, 2)}
						</text>
					</g>
				{/each}
			{:else}
				{#each ['Early', 'Spring', 'Midyear', 'Autumn', 'Late'] as phase, idx}
					{const px = $derived(PAD.left + (idx / 4) * innerW)}
					<text
						x={px}
						y={H - PAD.bottom + 22}
						text-anchor={idx === 0 ? 'start' : idx === 4 ? 'end' : 'middle'}
						class="axis-label-faint"
					>
						{phase} {selectedYear}
					</text>
				{/each}
			{/if}

			<!-- Rolling IQR volatility ribbon -->
			{#if iqrBandPath}
				<path d={iqrBandPath} fill="var(--ink)" opacity="0.06" />
			{/if}

			<!-- Individual watch marks -->
			<g pointer-events="none">
				{#each visibleEntries as entry, i (entry.id)}
					<circle
						cx={xScale(i)}
						cy={yScale(entry.rating)}
						r={selectedYear === 'all' ? 2.15 : 4.1}
						fill={dotColor(entry)}
						opacity={activeEntry
							? activeEntry.id === entry.id
								? 1
								: 0.25
							: selectedYear === 'all'
								? 0.48
								: 0.72}
					/>
				{/each}
			</g>

			<!-- Macro climate curve (all years) -->
			{#if macroCurvePath}
				<path
					d={macroCurvePath}
					fill="none"
					stroke="var(--ink)"
					stroke-width="1.5"
					stroke-dasharray="5 4"
					opacity="0.45"
					pointer-events="none"
				/>
			{/if}

			<!-- Primary LOWESS emotional barometer curve -->
			{#key selectedYear}
				<path
					d={microCurvePath}
					fill="none"
					stroke="var(--paper)"
					stroke-width="5.5"
					stroke-linecap="round"
					stroke-linejoin="round"
					opacity="0.9"
					pointer-events="none"
				/>
				<path
					d={microCurvePath}
					fill="none"
					stroke="var(--vermilion)"
					stroke-width="2.4"
					stroke-linecap="round"
					stroke-linejoin="round"
					class="draw-line"
					style="--path-len: 2600"
					pointer-events="none"
				/>
			{/key}

			<!-- Direct editorial annotations -->
			{#if selectedYear === 'all' && yearSpans.length > 0}
				{const y2017 = $derived(yearSpans.find((s) => s.year === 2017))}
				{const y2026 = $derived(yearSpans.find((s) => s.year === 2026))}
				{#if y2017}
					<g pointer-events="none">
						<text x={y2017.xMid} y={PAD.top - 14} text-anchor="middle" class="callout-label">
							Warmest year · 7.69
						</text>
						<line
							x1={y2017.xMid}
							x2={y2017.xMid}
							y1={PAD.top - 9}
							y2={yScale(7.9)}
							stroke="var(--ink-faint)"
							stroke-width="1"
						/>
					</g>
				{/if}
				{#if y2026}
					<g pointer-events="none">
						<text
							x={y2026.xMid}
							y={PAD.top - 14}
							text-anchor="middle"
							class="callout-label"
							style:fill="var(--vermilion)"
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
							r="6.5"
							fill="none"
							stroke="var(--ink)"
							stroke-width="1.2"
						/>
						<text
							x={alignEnd ? ax - 10 : ax + 10}
							y={ann.kind === 'peak' ? ay + 4 : ay - 6}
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
						stroke="var(--ink)"
						stroke-width="1"
						opacity="0.32"
					/>
					<circle
						cx={hx}
						cy={hy}
						r="7"
						fill="var(--paper)"
						stroke={dotColor(activeEntry)}
						stroke-width="2.5"
					/>
				</g>
			{/if}
		</svg>
	</div>

	<div class="plate-foot">
		<div class="legend">
			{#if colorLens === 'format'}
				<span class="legend-item"><span class="swatch" style:background="var(--vermilion)"></span>Film</span>
				<span class="legend-item"><span class="swatch" style:background="var(--cobalt)"></span>TV & Miniseries</span>
				<span class="legend-item"><span class="swatch" style:background="var(--ochre)"></span>Short</span>
				<span class="legend-item"><span class="swatch" style:background="var(--sage)"></span>Special</span>
			{:else if colorLens === 'era'}
				<span class="legend-item"><span class="swatch" style:background="var(--vermilion)"></span>New Release (≤1 yr)</span>
				<span class="legend-item"><span class="swatch" style:background="var(--cobalt)"></span>Recent (2–5 yrs)</span>
				<span class="legend-item"><span class="swatch" style:background="var(--sage)"></span>Catalog (6–15 yrs)</span>
				<span class="legend-item"><span class="swatch" style:background="var(--ochre)"></span>Nostalgia (16+ yrs)</span>
			{:else}
				<span class="legend-item"><span class="swatch" style:background="var(--vermilion)"></span>Higher than IMDb (+0.75)</span>
				<span class="legend-item"><span class="swatch" style:background="var(--ink-muted)"></span>Within ±0.75</span>
				<span class="legend-item"><span class="swatch" style:background="var(--cobalt)"></span>Lower than IMDb (−0.75)</span>
			{/if}
		</div>
		<div class="legend">
			<span class="legend-item">
				<span class="swatch-line" style:background="var(--vermilion)"></span>
				LOWESS mood wave
			</span>
			<span class="legend-item">
				<span class="swatch-band"></span>
				Rolling IQR band
			</span>
		</div>
	</div>
</div>

<style>
	.year-latest {
		color: var(--vermilion);
	}

	.readout {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		justify-content: space-between;
		gap: 0.5rem 1.5rem;
		min-height: 2.25rem;
		padding-bottom: 0.65rem;
	}

	.readout-main {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		gap: 0.35rem 0.85rem;
		min-width: 0;
	}

	.readout-id {
		font-size: 0.72rem;
		color: var(--vermilion);
		letter-spacing: 0.04em;
	}

	.readout-title {
		font-size: 1.08rem;
		font-weight: 500;
		color: var(--ink);
	}

	.readout-meta {
		font-size: 0.74rem;
		color: var(--ink-muted);
	}

	.readout-scores {
		display: inline-flex;
		align-items: baseline;
		gap: 0.3rem;
		font-size: 0.82rem;
		flex-shrink: 0;
	}

	.score-juan {
		font-size: 1.05rem;
		font-weight: 600;
		color: var(--ink);
	}

	.score-sep,
	.score-imdb {
		color: var(--ink-muted);
		font-size: 0.74rem;
	}

	.score-imdb {
		margin-left: 0.55rem;
	}

	.score-diff {
		font-size: 0.74rem;
		font-weight: 600;
	}

	.readout-hint {
		font-size: 0.7rem;
		letter-spacing: 0.06em;
		text-transform: uppercase;
		color: var(--ink-faint);
	}

	.svg-frame {
		width: 100%;
		overflow: hidden;
	}

	.barometer-svg {
		display: block;
		width: 100%;
		height: auto;
		cursor: crosshair;
		touch-action: pan-y;
	}

	.year-tick {
		cursor: pointer;
	}

	.year-tick:hover text {
		fill: var(--vermilion) !important;
	}

	.plate-foot {
		display: flex;
		flex-wrap: wrap;
		justify-content: space-between;
		gap: 0.65rem 1.5rem;
		margin-top: 0.85rem;
		padding-top: 0.65rem;
		border-top: 1px solid var(--rule);
	}

	.swatch-band {
		width: 14px;
		height: 8px;
		background: var(--ink);
		opacity: 0.14;
		display: inline-block;
		border-radius: 1px;
	}
</style>
