<script lang="ts">
	import { fmtRating, imdbUrl, jpmdb } from '$lib/data';
	import type { GenreProfile, HighlightRef, WatchEntry } from '$lib/types';

	const latestYear = jpmdb.meta.latest_year;
	const latestSummary = jpmdb.yearly[jpmdb.yearly.length - 1];
	const years = jpmdb.meta.years;

	// Build 2026-first genre stats & chronological entry lists
	const historicByGenre = new Map<string, GenreProfile>(
		jpmdb.genres.map((g) => [g.genre, g])
	);

	const entries2026ByGenre = new Map<string, WatchEntry[]>();
	const genres2026: GenreProfile[] = (() => {
		const map = new Map<
			string,
			{ ratings: number[]; entries: WatchEntry[]; titles: HighlightRef[] }
		>();
		for (const e of jpmdb.entries) {
			if (e.watched_year !== latestYear) continue;
			for (const g of e.genres) {
				let bucket = map.get(g);
				if (!bucket) {
					bucket = { ratings: [], entries: [], titles: [] };
					map.set(g, bucket);
				}
				bucket.ratings.push(e.rating);
				bucket.entries.push(e);
				bucket.titles.push({
					id: e.id,
					title: e.title,
					tconst: e.tconst,
					rating: e.rating,
					imdb: e.imdb,
					watched_year: e.watched_year,
					start_year: e.start_year,
					format: e.format
				});
			}
		}

		const rows: GenreProfile[] = [];
		for (const [genre, bucket] of map.entries()) {
			if (bucket.ratings.length < 5) continue;
			bucket.entries.sort((a, b) => a.watched_order - b.watched_order);
			entries2026ByGenre.set(genre, bucket.entries);
			const mean =
				bucket.ratings.reduce((s, r) => s + r, 0) / bucket.ratings.length;
			const topTitles = [...bucket.titles]
				.sort((a, b) => b.rating - a.rating)
				.slice(0, 4);
			const hist = historicByGenre.get(genre);
			const yearly = hist?.yearly ?? [
				{ year: latestYear, count: bucket.ratings.length, mean }
			];
			rows.push({
				genre,
				count: bucket.ratings.length,
				mean,
				median: mean,
				std: 0,
				mean_diff: null,
				pct_high: 0,
				pct_low: 0,
				yearly,
				top_titles: topTitles
			});
		}
		return rows.sort((a, b) => b.mean - a.mean);
	})();

	let scope = $state<'2026' | 'all'>('2026');
	let selectedGenre = $state<string>(genres2026[0]?.genre ?? 'Documentary');
	let hoveredGenre = $state<string | null>(null);
	let activeDot = $state<WatchEntry | null>(null);
	let sparkSvgEl = $state<SVGSVGElement | null>(null);

	const activeList = $derived(scope === '2026' ? genres2026 : jpmdb.genres);
	const refAvg = $derived(scope === '2026' ? latestSummary.mean : jpmdb.meta.overall_mean);

	const activeGenre = $derived.by(() => {
		const target = hoveredGenre ?? selectedGenre;
		return activeList.find((g) => g.genre === target) ?? activeList[0];
	});

	const active2026Entries = $derived(
		activeGenre ? (entries2026ByGenre.get(activeGenre.genre) ?? []) : []
	);

	function selectGenre(genre: string) {
		selectedGenre = genre;
		activeDot = null;
	}

	function setScope(next: '2026' | 'all') {
		scope = next;
		hoveredGenre = null;
		activeDot = null;
		const list = next === '2026' ? genres2026 : jpmdb.genres;
		if (!list.some((g) => g.genre === selectedGenre)) {
			selectedGenre = list[0]?.genre ?? 'Documentary';
		}
	}

	// Left: ranked horizontal lollipop bars
	const GW = 540;
	const ROW_H = 31;
	const GPAD = { top: 22, right: 56, bottom: 26, left: 108 };
	const GH = $derived(GPAD.top + GPAD.bottom + activeList.length * ROW_H);
	const gInnerW = GW - GPAD.left - GPAD.right;

	const MIN_SCORE = $derived(scope === '2026' ? 5.0 : 5.5);
	const MAX_SCORE = 8.5;

	function gx(v: number): number {
		const c = Math.max(MIN_SCORE, Math.min(MAX_SCORE, v));
		return GPAD.left + ((c - MIN_SCORE) / (MAX_SCORE - MIN_SCORE)) * gInnerW;
	}

	function genreTone(avg: number): string {
		const delta = avg - refAvg;
		if (delta >= 0.4) return 'var(--vermilion)';
		if (delta >= 0.05) return 'var(--ochre)';
		if (delta >= -0.3) return 'var(--sage)';
		return 'var(--cobalt)';
	}

	// Right spotlight plot dimensions
	const SW = 440;
	const SH = 120;
	const SPAD = { top: 14, right: 16, bottom: 24, left: 30 };
	const sInnerW = SW - SPAD.left - SPAD.right;
	const sInnerH = SH - SPAD.top - SPAD.bottom;

	// 2026 chronological plot scales (x = year_progress 0..1, y = rating 0..10)
	function x2026(progress: number): number {
		return SPAD.left + Math.max(0, Math.min(1, progress)) * sInnerW;
	}

	function y2026(rating: number): number {
		const clamped = Math.max(0, Math.min(10, rating));
		return SPAD.top + ((10 - clamped) / 10) * sInnerH;
	}

	// Smooth local trendline across 2026 for the selected genre
	const trend2026Path = $derived.by(() => {
		const pts = active2026Entries;
		if (pts.length < 2) return '';
		if (pts.length <= 7) {
			return (
				'M' +
				pts
					.map((e) => `${x2026(e.year_progress).toFixed(1)},${y2026(e.rating).toFixed(1)}`)
					.join(' L')
			);
		}
		const minP = pts[0].year_progress;
		const maxP = pts[pts.length - 1].year_progress;
		const span = Math.max(0.05, maxP - minP);
		const sigma = 0.14;
		const twoS2 = 2 * sigma * sigma;
		const steps = 28;
		const coords: string[] = [];
		for (let i = 0; i <= steps; i++) {
			const p = minP + (i / steps) * span;
			let wSum = 0;
			let vSum = 0;
			for (const e of pts) {
				const dp = e.year_progress - p;
				const w = Math.exp(-(dp * dp) / twoS2);
				wSum += w;
				vSum += w * e.rating;
			}
			const yVal = wSum > 0 ? vSum / wSum : activeGenre.mean;
			coords.push(`${x2026(p).toFixed(1)},${y2026(yVal).toFixed(1)}`);
		}
		return `M${coords.join(' L')}`;
	});

	// All-years 2016-2026 sparkline path
	const sparkPath = $derived.by(() => {
		if (!activeGenre) return '';
		const pts = activeGenre.yearly
			.filter((p) => p.count >= 1)
			.map((p) => {
				const idx = years.indexOf(p.year);
				const x = SPAD.left + (idx / Math.max(1, years.length - 1)) * sInnerW;
				const clamped = Math.max(4.5, Math.min(9.5, p.mean));
				const y = SPAD.top + ((9.5 - clamped) / 5) * sInnerH;
				return `${x.toFixed(1)},${y.toFixed(1)}`;
			});
		return pts.length > 1 ? `M${pts.join(' L')}` : '';
	});

	function pickClosest2026Dot(clientX: number, clientY: number): WatchEntry | null {
		if (!sparkSvgEl || active2026Entries.length === 0) return null;
		const rect = sparkSvgEl.getBoundingClientRect();
		const rx = ((clientX - rect.left) / rect.width) * SW;
		const ry = ((clientY - rect.top) / rect.height) * SH;
		let best: WatchEntry | null = null;
		let bestD = 900;
		for (const e of active2026Entries) {
			const dx = x2026(e.year_progress) - rx;
			const dy = y2026(e.rating) - ry;
			const d = dx * dx + dy * dy;
			if (d < bestD) {
				bestD = d;
				best = e;
			}
		}
		return best;
	}

	function onSparkMove(e: PointerEvent) {
		if (e.pointerType !== 'mouse' || scope !== '2026') return;
		activeDot = pickClosest2026Dot(e.clientX, e.clientY);
	}

	function onSparkLeave(e: PointerEvent) {
		if (e.pointerType !== 'mouse') return;
		activeDot = null;
	}

	function onSparkClick(e: MouseEvent) {
		if (scope !== '2026') return;
		const hit = pickClosest2026Dot(e.clientX, e.clientY);
		activeDot = hit && activeDot?.id === hit.id ? null : hit;
	}

	function onRowEnter(e: PointerEvent, genre: string) {
		if (e.pointerType !== 'mouse') return;
		hoveredGenre = genre;
		activeDot = null;
	}

	function onListLeave(e: PointerEvent) {
		if (e.pointerType !== 'mouse') return;
		hoveredGenre = null;
	}
</script>

<div class="control-strip">
	<div class="tab-group" role="group" aria-label="Timeframe">
		<button class="tab-btn" aria-pressed={scope === '2026'} onclick={() => setScope('2026')}>
			2026
		</button>
		<button class="tab-btn" aria-pressed={scope === 'all'} onclick={() => setScope('all')}>
			All years
		</button>
	</div>
</div>

<div class="genre-grid">
	<!-- Left: Ranked Favorite Genres -->
	<div class="rank-col">
		<div class="sub-head">
			<span class="mono sub-kicker">Average score</span>
		</div>

		<svg
			viewBox="0 0 {GW} {GH}"
			class="rank-svg"
			role="img"
			aria-label="Your average score by genre"
			onpointerleave={onListLeave}
		>
			{#each scope === '2026' ? [5, 6, 7, 8] : [6, 7, 8] as t}
				<line
					x1={gx(t)}
					x2={gx(t)}
					y1={GPAD.top}
					y2={GH - GPAD.bottom}
					stroke="var(--rule)"
					stroke-dasharray="2 4"
				/>
				<text x={gx(t)} y={GH - 8} text-anchor="middle" class="axis-label">
					{t}.0
				</text>
			{/each}

			<!-- Scope average reference line -->
			<line
				x1={gx(refAvg)}
				x2={gx(refAvg)}
				y1={GPAD.top - 4}
				y2={GH - GPAD.bottom}
				stroke="var(--ink-faint)"
				stroke-dasharray="4 4"
			/>
			<text
				x={gx(refAvg)}
				y={GPAD.top - 8}
				text-anchor="middle"
				class="axis-label-faint"
			>
				avg {fmtRating(refAvg, 2)}
			</text>

			{#each activeList as g, idx (g.genre)}
				{const y = $derived(GPAD.top + idx * ROW_H + ROW_H / 2)}
				{const isSel = $derived(g.genre === activeGenre.genre)}
				{const color = $derived(genreTone(g.mean))}
				<!-- svelte-ignore a11y_click_events_have_key_events -->
				<!-- svelte-ignore a11y_no_static_element_interactions -->
				<g
					class="genre-row"
					onclick={() => selectGenre(g.genre)}
					onpointerenter={(e) => onRowEnter(e, g.genre)}
				>
					<rect
						x={0}
						y={y - ROW_H / 2}
						width={GW}
						height={ROW_H}
						fill={isSel ? 'var(--paper-wash)' : 'transparent'}
						rx="3"
					/>
					<text
						x={GPAD.left - 12}
						y={y + 4}
						text-anchor="end"
						class="genre-name"
						fill={isSel ? 'var(--ink)' : 'var(--ink-muted)'}
						font-weight={isSel ? '600' : '400'}
					>
						{g.genre}
					</text>

					<line
						x1={GPAD.left}
						x2={gx(g.mean)}
						y1={y}
						y2={y}
						stroke={color}
						stroke-width={isSel ? 5 : 3}
						stroke-linecap="round"
						opacity={hoveredGenre && !isSel ? 0.25 : isSel ? 0.95 : 0.72}
					/>
					<circle
						cx={gx(g.mean)}
						cy={y}
						r={isSel ? 5.5 : 4.2}
						fill={color}
						stroke="var(--paper)"
						stroke-width="1.4"
						opacity={hoveredGenre && !isSel ? 0.3 : 1}
					/>

					<text
						x={GW - 4}
						y={y + 3.5}
						text-anchor="end"
						class="axis-label"
						fill={isSel ? 'var(--ink)' : 'var(--ink-muted)'}
					>
						{fmtRating(g.mean, 2)}
					</text>
				</g>
			{/each}
		</svg>
	</div>

	<!-- Right: Genre Spotlight -->
	{#if activeGenre}
		<div class="spotlight-col">
			<div class="spotlight-head">
				<h3 class="serif sp-name" style:color={genreTone(activeGenre.mean)}>
					{activeGenre.genre}
				</h3>
				<div class="sp-stats mono">
					<span class="sp-big">{fmtRating(activeGenre.mean, 2)}</span>
					<span class="sp-sub">
						{activeGenre.count} {scope === '2026' ? 'in 2026' : 'watched'}
					</span>
				</div>
			</div>

			<div class="sp-trend">
				<!-- Fixed-height plot header so tapping dots never shifts the SVG -->
				<div class="sp-plot-head">
					{#if scope === '2026' && activeDot}
						<a
							class="serif sp-dot-title"
							href={imdbUrl(activeDot.tconst)}
							target="_blank"
							rel="noreferrer"
						>
							{activeDot.title}
						</a>
						<span class="mono sp-dot-meta">
							#{activeDot.watched_order} ·
							<strong style:color={genreTone(activeGenre.mean)}>
								{fmtRating(activeDot.rating)}
							</strong>
						</span>
					{:else}
						<span class="mono sp-label">
							{scope === '2026' ? 'Across 2026' : 'By year'}
						</span>
					{/if}
				</div>

				{#if scope === '2026'}
					<!-- svelte-ignore a11y_click_events_have_key_events -->
					<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
					<svg
						bind:this={sparkSvgEl}
						viewBox="0 0 {SW} {SH}"
						class="spark-svg is-interactive"
						role="img"
						aria-label="{activeGenre.genre} scores across 2026"
						onpointermove={onSparkMove}
						onpointerleave={onSparkLeave}
						onclick={onSparkClick}
					>
						{#each [2, 6, 10] as t}
							{const y = $derived(y2026(t))}
							<line
								x1={SPAD.left}
								x2={SW - SPAD.right}
								y1={y}
								y2={y}
								stroke="var(--rule)"
								stroke-dasharray="2 4"
							/>
							<text x={SPAD.left - 8} y={y + 3.5} text-anchor="end" class="axis-label-faint">
								{t}
							</text>
						{/each}

						<!-- 2026 overall average baseline -->
						<line
							x1={SPAD.left}
							x2={SW - SPAD.right}
							y1={y2026(refAvg)}
							y2={y2026(refAvg)}
							stroke="var(--ink-faint)"
							stroke-dasharray="4 4"
							opacity="0.7"
						/>

						<!-- Local 2026 trendline -->
						{#if trend2026Path}
							<path
								d={trend2026Path}
								fill="none"
								stroke={genreTone(activeGenre.mean)}
								stroke-width="2"
								stroke-linecap="round"
								stroke-linejoin="round"
								opacity={active2026Entries.length > 7 ? 0.9 : 0.6}
							/>
						{/if}

						<!-- Every 2026 watch in this genre -->
						{#each active2026Entries as entry (entry.id)}
							{const isSel = $derived(activeDot?.id === entry.id)}
							{const baseR = $derived(
								active2026Entries.length > 35 ? 2.6 : active2026Entries.length > 16 ? 3.2 : 4.0
							)}
							<circle
								cx={x2026(entry.year_progress)}
								cy={y2026(entry.rating)}
								r={isSel ? baseR + 2 : baseR}
								fill={genreTone(activeGenre.mean)}
								stroke={isSel ? 'var(--ink)' : 'var(--paper-deep)'}
								stroke-width={isSel ? 1.8 : 0.8}
								opacity={activeDot && !isSel ? 0.35 : active2026Entries.length > 25 ? 0.72 : 0.95}
							/>
						{/each}

						{#each [
							{ label: 'Early 2026', p: 0, anchor: 'start' },
							{ label: 'Mid', p: 0.5, anchor: 'middle' },
							{ label: 'Late 2026', p: 1, anchor: 'end' }
						] as tick}
							<text
								x={x2026(tick.p)}
								y={SH - 5}
								text-anchor={tick.anchor}
								class="axis-label-faint"
							>
								{tick.label}
							</text>
						{/each}
					</svg>
				{:else}
					<svg
						viewBox="0 0 {SW} {SH}"
						class="spark-svg"
						role="img"
						aria-label="{activeGenre.genre} score by year"
					>
						{#each [5, 7, 9] as t}
							{const y = $derived(SPAD.top + ((9.5 - t) / 5) * sInnerH)}
							<line
								x1={SPAD.left}
								x2={SW - SPAD.right}
								y1={y}
								y2={y}
								stroke="var(--rule)"
								stroke-dasharray="2 4"
							/>
							<text x={SPAD.left - 8} y={y + 3.5} text-anchor="end" class="axis-label-faint">
								{t}
							</text>
						{/each}

						<path
							d={sparkPath}
							fill="none"
							stroke={genreTone(activeGenre.mean)}
							stroke-width="2.2"
							stroke-linecap="round"
							stroke-linejoin="round"
						/>

						{#each activeGenre.yearly as pt}
							{const idx = $derived(years.indexOf(pt.year))}
							{const x = $derived(SPAD.left + (idx / Math.max(1, years.length - 1)) * sInnerW)}
							{const clamped = $derived(Math.max(4.5, Math.min(9.5, pt.mean)))}
							{const y = $derived(SPAD.top + ((9.5 - clamped) / 5) * sInnerH)}
							<circle cx={x} cy={y} r="3" fill={genreTone(activeGenre.mean)} />
							{#if idx % 2 === 0 || pt.year === 2026}
								<text x={x} y={SH - 5} text-anchor="middle" class="axis-label-faint">
									{pt.year === 2016 || pt.year === 2026 ? pt.year : `'${String(pt.year).slice(2)}`}
								</text>
							{/if}
						{/each}
					</svg>
				{/if}
			</div>

			{#if activeGenre.top_titles.length > 0}
				<div class="sp-favorites">
					<span class="mono sp-label">
						{scope === '2026' ? '2026 top picks' : 'Top picks'}
					</span>
					<ol class="fav-list">
						{#each activeGenre.top_titles as item}
							<li class="fav-row">
								<a
									class="serif fav-title"
									href={imdbUrl(item.tconst)}
									target="_blank"
									rel="noreferrer"
								>
									{item.title}
								</a>
								<span class="mono fav-meta">
									{scope === '2026' ? (item.start_year ?? '') : item.watched_year}
									<strong style:color={genreTone(activeGenre.mean)}>
										{fmtRating(item.rating)}
									</strong>
								</span>
							</li>
						{/each}
					</ol>
				</div>
			{/if}
		</div>
	{/if}
</div>

<style>
	.rank-col,
	.spotlight-col {
		min-width: 0;
	}

	.genre-grid {
		display: grid;
		grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
		gap: 2.5rem;
		align-items: start;
	}

	@media (max-width: 900px) {
		.genre-grid {
			grid-template-columns: 1fr;
			gap: 2rem;
		}
	}

	.sub-head {
		padding-bottom: 0.65rem;
		margin-bottom: 0.65rem;
		border-bottom: 1px solid var(--rule);
	}

	.sub-kicker {
		font-size: 0.72rem;
		letter-spacing: 0.1em;
		text-transform: uppercase;
		color: var(--ink);
	}

	.rank-svg {
		width: 100%;
		height: auto;
		display: block;
	}

	.genre-row {
		cursor: pointer;
	}

	.genre-name {
		font-family: var(--font-sans);
		font-size: 12.5px;
	}

	.spotlight-col {
		padding: 1.4rem 1.5rem;
		background: var(--paper-deep);
		border: 1px solid var(--rule);
		border-radius: 4px;
		display: flex;
		flex-direction: column;
		gap: 1.35rem;
	}

	.spotlight-head {
		display: flex;
		justify-content: space-between;
		align-items: baseline;
		gap: 1rem;
		padding-bottom: 1rem;
		border-bottom: 1px solid var(--rule);
	}

	.sp-name {
		font-size: 1.75rem;
		font-weight: 400;
		margin: 0;
		line-height: 1.1;
	}

	.sp-stats {
		text-align: right;
	}

	.sp-big {
		display: block;
		font-size: 1.4rem;
		font-weight: 600;
		color: var(--ink);
		line-height: 1.1;
	}

	.sp-sub {
		font-size: 0.72rem;
		color: var(--ink-muted);
	}

	/* Fixed-height plot header so tapping dots in 2026 plot never shifts the SVG */
	.sp-plot-head {
		display: flex;
		flex-direction: column;
		justify-content: flex-end;
		gap: 0.15rem;
		height: 2.85rem;
		margin-bottom: 0.35rem;
		overflow: hidden;
	}

	.sp-label {
		display: block;
		font-size: 0.68rem;
		letter-spacing: 0.1em;
		text-transform: uppercase;
		color: var(--ink-muted);
	}

	.sp-favorites .sp-label {
		margin-bottom: 0.55rem;
	}

	.sp-dot-title {
		font-size: 0.96rem;
		line-height: 1.2;
		color: var(--ink);
		display: -webkit-box;
		-webkit-line-clamp: 1;
		line-clamp: 1;
		-webkit-box-orient: vertical;
		overflow: hidden;
	}

	.sp-dot-meta {
		font-size: 0.72rem;
		color: var(--ink-muted);
	}

	.spark-svg {
		width: 100%;
		height: auto;
		display: block;
	}

	.spark-svg.is-interactive {
		cursor: crosshair;
	}

	.fav-list {
		list-style: none;
		margin: 0;
		padding: 0;
		display: flex;
		flex-direction: column;
		gap: 0.55rem;
	}

	.fav-row {
		display: flex;
		justify-content: space-between;
		align-items: flex-start;
		gap: 0.75rem;
		padding-bottom: 0.5rem;
		border-bottom: 1px solid var(--rule);
	}

	.fav-row:last-child {
		border-bottom: none;
		padding-bottom: 0;
	}

	.fav-title {
		font-size: 1rem;
		line-height: 1.3;
		min-width: 0;
		overflow-wrap: break-word;
	}

	.fav-meta {
		display: flex;
		align-items: baseline;
		gap: 0.65rem;
		font-size: 0.74rem;
		color: var(--ink-muted);
		flex-shrink: 0;
		padding-top: 0.12rem;
	}

	.fav-meta strong {
		font-size: 0.84rem;
	}
</style>
