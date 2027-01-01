<script lang="ts">
	import { fmtDiff, fmtRating, imdbUrl, jpmdb } from '$lib/data';
	import type { WatchEntry } from '$lib/types';

	type ColorLens = 'format' | 'age' | 'diff';
	type Scope = 'recent3' | 'all' | number;

	const latestYear = jpmdb.meta.latest_year;
	const recent3Start = latestYear - 2;

	let stageW = $state(1040);
	let selectedScope = $state<Scope>(latestYear);
	let colorLens = $state<ColorLens>('format');
	let hoveredIdx = $state<number | null>(null);
	let hoveredLegend = $state<string | null>(null);
	let pinnedLegend = $state<string | null>(null);

	const activeLegend = $derived(hoveredLegend ?? pinnedLegend);
	const isMultiYear = $derived(selectedScope === 'all' || selectedScope === 'recent3');
	const isCompact = $derived(stageW > 0 && stageW < 600);

	const W = $derived(isCompact ? 440 : 1040);
	const H = $derived(isCompact ? 275 : 385);
	const PAD = $derived(
		isCompact
			? { top: 26, right: 14, bottom: 40, left: 28 }
			: { top: 28, right: 20, bottom: 44, left: 38 }
	);
	const innerW = $derived(W - PAD.left - PAD.right);
	const innerH = $derived(H - PAD.top - PAD.bottom);

	const visibleEntries = $derived.by(() => {
		if (selectedScope === 'all') return jpmdb.entries;
		if (selectedScope === 'recent3') {
			return jpmdb.entries.filter((e) => e.watched_year >= recent3Start);
		}
		return jpmdb.entries.filter((e) => e.watched_year === selectedScope);
	});

	const visibleYears = $derived.by(() => {
		if (selectedScope === 'all') return jpmdb.yearly;
		if (selectedScope === 'recent3') {
			return jpmdb.yearly.filter((y) => y.year >= recent3Start);
		}
		return jpmdb.yearly.filter((y) => y.year === selectedScope);
	});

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
				{ key: 'New Release', label: 'New (≤1 yr)', color: 'var(--vermilion)' },
				{ key: 'Recent', label: 'Recent (2–5 yrs)', color: 'var(--cobalt)' },
				{ key: 'Catalog', label: 'Older (6–15 yrs)', color: 'var(--sage)' },
				{ key: 'Nostalgia', label: 'Throwbacks (16+ yrs)', color: 'var(--ochre)' }
			];
		}
		return [
			{ key: 'Warmer', label: 'Liked more (+1.0+)', color: 'var(--vermilion)' },
			{ key: 'Same', label: 'About the same', color: 'var(--ink-muted)' },
			{ key: 'Harsher', label: 'Liked less (−1.0−)', color: 'var(--cobalt)' }
		];
	});

	function smoothSeries(vals: number[], sigma: number): number[] {
		const n = vals.length;
		const radius = Math.ceil(sigma * 3);
		const weights: number[] = [];
		for (let k = -radius; k <= radius; k++) {
			weights.push(Math.exp(-0.5 * (k / sigma) * (k / sigma)));
		}
		const out = new Array<number>(n);
		for (let i = 0; i < n; i++) {
			let num = 0;
			let den = 0;
			const lo = Math.max(0, i - radius);
			const hi = Math.min(n - 1, i + radius);
			for (let j = lo; j <= hi; j++) {
				const w = weights[j - i + radius];
				num += vals[j] * w;
				den += w;
			}
			out[i] = num / den;
		}
		return out;
	}

	const trendValues = $derived.by(() => {
		if (visibleEntries.length === 0) return [];
		if (selectedScope === 'all') return visibleEntries.map((e) => e.trend_micro);
		if (selectedScope === 'recent3') {
			return smoothSeries(
				visibleEntries.map((e) => e.rating),
				5.5
			);
		}
		return visibleEntries.map((e) => e.trend_year);
	});

	const trendPath = $derived.by(() => {
		if (visibleEntries.length === 0) return '';
		const step = visibleEntries.length > 700 ? 2 : 1;
		const pts: string[] = [];
		for (let i = 0; i < visibleEntries.length; i += step) {
			pts.push(`${i === 0 ? 'M' : 'L'}${xScale(i).toFixed(1)},${yScale(trendValues[i]).toFixed(1)}`);
		}
		const lastIdx = visibleEntries.length - 1;
		if (lastIdx % step !== 0) {
			pts.push(`L${xScale(lastIdx).toFixed(1)},${yScale(trendValues[lastIdx]).toFixed(1)}`);
		}
		return pts.join(' ');
	});

	const yearSpans = $derived.by(() => {
		if (!isMultiYear) return [];
		const spans: {
			year: number;
			startX: number;
			endX: number;
			midX: number;
			avg: number;
		}[] = [];
		let cursor = 0;
		for (const y of visibleYears) {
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

	const yearAnnotations = $derived.by(() => {
		if (isMultiYear || visibleEntries.length === 0) return [];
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

	const scopeSummary = $derived.by(() => {
		if (visibleEntries.length === 0) return { label: '', count: 0, avg: 0 };
		const sum = visibleEntries.reduce((acc, e) => acc + e.rating, 0);
		const avg = sum / visibleEntries.length;
		const label =
			selectedScope === 'all'
				? '2016–2026'
				: selectedScope === 'recent3'
					? `${recent3Start}–${latestYear}`
					: String(selectedScope);
		return { label, count: visibleEntries.length, avg };
	});

	const activeEntry = $derived(hoveredIdx !== null ? visibleEntries[hoveredIdx] ?? null : null);

	let svgEl = $state<SVGSVGElement | null>(null);

	function pickClosestEntry(clientX: number, clientY: number): number | null {
		if (!svgEl || visibleEntries.length === 0) return null;
		const rect = svgEl.getBoundingClientRect();
		const relX = ((clientX - rect.left) / rect.width) * W;
		const relY = ((clientY - rect.top) / rect.height) * H;
		const t = Math.max(0, Math.min(1, (relX - PAD.left) / innerW));
		const approx = Math.round(t * (visibleEntries.length - 1));
		const windowRadius = selectedScope === 'all' ? 14 : selectedScope === 'recent3' ? 9 : 6;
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
		return bestIdx;
	}

	function handlePointerMove(event: PointerEvent) {
		if (event.pointerType !== 'mouse') return;
		hoveredIdx = pickClosestEntry(event.clientX, event.clientY);
	}

	function handlePointerLeave(event: PointerEvent) {
		if (event.pointerType !== 'mouse') return;
		hoveredIdx = null;
	}

	function handleSvgClick(event: MouseEvent) {
		// Intentional tap on touch devices inspects the tapped watch without firing during scroll
		hoveredIdx = pickClosestEntry(event.clientX, event.clientY);
	}

	function setScope(next: Scope) {
		selectedScope = next;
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

	function onLegendEnter(e: PointerEvent, key: string) {
		if (e.pointerType !== 'mouse') return;
		hoveredLegend = key;
	}

	function onLegendLeave(e: PointerEvent) {
		if (e.pointerType !== 'mouse') return;
		hoveredLegend = null;
	}

	const hoveredLocalIdx = $derived(hoveredIdx ?? -1);
	const dotRadius = $derived(
		selectedScope === 'all'
			? isCompact
				? 1.7
				: 2.15
			: selectedScope === 'recent3'
				? isCompact
					? 2.2
					: 2.8
				: isCompact
					? 3.1
					: 3.7
	);
</script>

<div class="timeline-wrap">
	<!-- Controls -->
	<div class="control-strip">
		<div class="tab-group" role="group" aria-label="Timeframe">
			<button
				class="tab-btn"
				aria-pressed={selectedScope === latestYear}
				onclick={() => setScope(latestYear)}
			>
				{latestYear}
			</button>
			<button
				class="tab-btn"
				aria-pressed={selectedScope === 'recent3'}
				onclick={() => setScope('recent3')}
			>
				{recent3Start}–{String(latestYear).slice(2)}
			</button>
			<button
				class="tab-btn"
				aria-pressed={selectedScope === 'all'}
				onclick={() => setScope('all')}
			>
				All years
			</button>

			<select
				aria-label="Pick a specific year"
				class="year-select mono"
				value={typeof selectedScope === 'number' ? String(selectedScope) : ''}
				onchange={(e) => {
					const v = e.currentTarget.value;
					if (v) setScope(Number(v));
				}}
			>
				<option value="" disabled>Year…</option>
				{#each [...jpmdb.meta.years].reverse() as yr}
					<option value={String(yr)}>{yr}</option>
				{/each}
			</select>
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
		{:else}
			<div class="readout-main">
				<span class="mono readout-idx">{scopeSummary.label}</span>
				<span class="mono readout-meta">
					{scopeSummary.count.toLocaleString()} watches · avg {fmtRating(scopeSummary.avg, 2)}
				</span>
			</div>
		{/if}
	</div>

	<!-- Primary SVG Timeline -->
	<div class="chart-stage" bind:clientWidth={stageW}>
		<!-- svelte-ignore a11y_click_events_have_key_events -->
		<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
		<svg
			bind:this={svgEl}
			viewBox="0 0 {W} {H}"
			class="timeline-svg"
			role="img"
			aria-label="Your ratings in watch order"
			onpointermove={handlePointerMove}
			onpointerleave={handlePointerLeave}
			onclick={handleSvgClick}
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
				<text x={PAD.left - 8} y={yScale(tick) + 3.5} text-anchor="end" class="axis-label">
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
				avg {fmtRating(jpmdb.meta.overall_mean, 2)}
			</text>

			<!-- Multi-year dividers + clickable year labels -->
			{#if isMultiYear}
				{#each yearSpans as span, i}
					{const showLabel = $derived(!isCompact || selectedScope === 'recent3' || i % 2 === 0 || span.year === latestYear)}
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
					{#if span.year === latestYear}
						<rect
							x={span.startX}
							y={PAD.top}
							width={Math.max(0, W - PAD.right - span.startX)}
							height={innerH}
							fill="var(--vermilion-soft)"
							opacity="0.2"
						/>
					{/if}
					<!-- svelte-ignore a11y_click_events_have_key_events -->
					<!-- svelte-ignore a11y_no_static_element_interactions -->
					<g
						class="year-axis-btn"
						onclick={(e) => {
							e.stopPropagation();
							setScope(span.year);
						}}
					>
						{#if showLabel}
							<text
								x={span.midX}
								y={H - PAD.bottom + 18}
								text-anchor="middle"
								class="axis-label"
								fill={span.year === latestYear ? 'var(--vermilion)' : undefined}
							>
								{isCompact && selectedScope === 'all' && span.year !== 2016 && span.year !== latestYear
									? `'${String(span.year).slice(2)}`
									: span.year}
							</text>
							{#if !isCompact || selectedScope === 'recent3'}
								<text
									x={span.midX}
									y={H - PAD.bottom + 31}
									text-anchor="middle"
									class="axis-label-faint"
								>
									{fmtRating(span.avg, 2)}
								</text>
							{/if}
						{/if}
					</g>
				{/each}
			{:else}
				{#each isCompact ? ['Early', 'Midyear', 'Late'] : ['Early', 'Spring', 'Midyear', 'Autumn', 'Late'] as phase, idx}
					{const denom = $derived(isCompact ? 2 : 4)}
					{const px = $derived(PAD.left + (idx / denom) * innerW)}
					<text
						x={px}
						y={H - PAD.bottom + 20}
						text-anchor={idx === 0 ? 'start' : idx === denom ? 'end' : 'middle'}
						class="axis-label"
					>
						{phase}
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
							: selectedScope === 'all'
								? 0.45
								: selectedScope === 'recent3'
									? 0.62
									: 0.78}
					/>
				{/each}
			</g>

			<!-- Responsive local trendline -->
			{#key `${selectedScope}-${visibleEntries.length}-${isCompact}`}
				<path
					d={trendPath}
					fill="none"
					stroke="var(--paper)"
					stroke-width="4.5"
					stroke-linecap="round"
					stroke-linejoin="round"
					opacity={activeLegend ? 0.25 : 0.75}
				/>
				<path
					d={trendPath}
					fill="none"
					stroke="var(--vermilion)"
					stroke-width="2.3"
					stroke-linecap="round"
					stroke-linejoin="round"
					class="draw-line"
					style="--path-len: 2600"
					opacity={activeLegend ? 0.28 : 1}
				/>
			{/key}

			<!-- Single-year peak & trough dot callouts -->
			{#each yearAnnotations as ann}
				{const ax = $derived(xScale(ann.idx))}
				{const ay = $derived(yScale(ann.entry.rating))}
				{const alignEnd = $derived(ax > W * 0.52)}
				<g pointer-events="none">
					<circle
						cx={ax}
						cy={ay}
						r="5.5"
						fill="none"
						stroke="var(--ink)"
						stroke-width="1.4"
					/>
					<text
						x={alignEnd ? ax - 9 : ax + 9}
						y={ann.kind === 'high' ? ay + 4 : ay - 2}
						text-anchor={alignEnd ? 'end' : 'start'}
						class="callout-label"
					>
						{ann.entry.title} ({fmtRating(ann.entry.rating)})
					</text>
				</g>
			{/each}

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
						r="5.5"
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
					onpointerenter={(e) => onLegendEnter(e, item.key)}
					onpointerleave={onLegendLeave}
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
		</div>
	</div>
</div>

<style>
	.timeline-wrap {
		width: 100%;
	}

	.year-select {
		font-size: 0.74rem;
		color: var(--ink-muted);
		background: var(--paper-deep);
		border: 1px solid var(--rule);
		border-radius: 3px;
		padding: 0.22rem 0.45rem;
		cursor: pointer;
	}

	.year-select:focus {
		color: var(--ink);
		border-color: var(--rule-strong);
	}

	.readout {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		justify-content: space-between;
		gap: 0.4rem 1.25rem;
		min-height: 2rem;
		padding-bottom: 0.55rem;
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
		font-size: 1.06rem;
		font-weight: 500;
		color: var(--ink);
	}

	.readout-meta {
		font-size: 0.75rem;
		color: var(--ink-muted);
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

	@media (hover: hover) {
		.year-axis-btn:hover text {
			fill: var(--vermilion);
		}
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
