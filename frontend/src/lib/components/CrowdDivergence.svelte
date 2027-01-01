<script lang="ts">
	import { fmtDiff, fmtRating, imdbUrl, jpmdb } from '$lib/data';
	import type { ExtremeEntry, WatchEntry } from '$lib/types';

	type DiffBucket = 'warmer' | 'same' | 'harsher';

	let hoveredEntry = $state<WatchEntry | null>(null);
	let hoveredBucket = $state<DiffBucket | null>(null);
	let pinnedBucket = $state<DiffBucket | null>(null);
	let extremeTab = $state<'loves' | 'pans'>('loves');
	let scope = $state<'all' | '2026'>('all');

	const activeBucket = $derived(hoveredBucket ?? pinnedBucket);

	const W = 540;
	const H = 415;
	const PAD = { top: 24, right: 20, bottom: 44, left: 46 };
	const innerW = W - PAD.left - PAD.right;
	const innerH = H - PAD.top - PAD.bottom;

	const minX = 1.5;
	const maxX = 10;

	function xPos(imdb: number): number {
		const c = Math.max(minX, Math.min(maxX, imdb));
		return PAD.left + ((c - minX) / (maxX - minX)) * innerW;
	}

	function yPos(rating: number): number {
		const c = Math.max(0, Math.min(10, rating));
		return PAD.top + ((10 - c) / 10) * innerH;
	}

	function diffBucket(diff: number | null): DiffBucket {
		if (diff === null) return 'same';
		if (diff >= 1.0) return 'warmer';
		if (diff <= -1.0) return 'harsher';
		return 'same';
	}

	function diffColor(diff: number | null): string {
		const b = diffBucket(diff);
		if (b === 'warmer') return 'var(--vermilion)';
		if (b === 'harsher') return 'var(--cobalt)';
		return 'var(--ink-muted)';
	}

	const scatterEntries = $derived(
		jpmdb.entries.filter(
			(e) =>
				e.imdb !== null &&
				(scope === 'all' || e.watched_year === jpmdb.meta.latest_year)
		)
	);

	const activeExtremes = $derived.by((): ExtremeEntry[] => {
		if (scope === 'all') {
			return (extremeTab === 'loves' ? jpmdb.contrarian_loves : jpmdb.contrarian_pans).slice(
				0,
				9
			);
		}
		const pool = jpmdb.entries.filter(
			(e) =>
				e.watched_year === jpmdb.meta.latest_year &&
				e.imdb !== null &&
				e.imdb_diff !== null &&
				(e.votes ?? 0) >= 2000
		);
		const sorted = [...pool].sort((a, b) =>
			extremeTab === 'loves'
				? (b.imdb_diff ?? 0) - (a.imdb_diff ?? 0)
				: (a.imdb_diff ?? 0) - (b.imdb_diff ?? 0)
		);
		return sorted.slice(0, 9).map((e) => ({
			id: e.id,
			watched_year: e.watched_year,
			title: e.title,
			tconst: e.tconst,
			format: e.format,
			start_year: e.start_year,
			rating: e.rating,
			imdb: e.imdb ?? 0,
			imdb_is_season: e.imdb_is_season,
			diff: e.imdb_diff ?? 0,
			votes: e.votes
		}));
	});

	const maxAbsDiff = 6.5;

	let svgEl = $state<SVGSVGElement | null>(null);

	function handlePointerMove(event: PointerEvent) {
		if (!svgEl) return;
		const rect = svgEl.getBoundingClientRect();
		const rx = ((event.clientX - rect.left) / rect.width) * W;
		const ry = ((event.clientY - rect.top) / rect.height) * H;
		let best: WatchEntry | null = null;
		let bestD = 320;
		for (const e of scatterEntries) {
			if (e.imdb === null) continue;
			if (activeBucket && diffBucket(e.imdb_diff) !== activeBucket) continue;
			const dx = xPos(e.imdb) - rx;
			const dy = yPos(e.rating) - ry;
			const d = dx * dx + dy * dy;
			if (d < bestD) {
				bestD = d;
				best = e;
			}
		}
		hoveredEntry = best;
	}

	function togglePin(b: DiffBucket) {
		pinnedBucket = pinnedBucket === b ? null : b;
	}

	const BUCKETS: { key: DiffBucket; label: string; color: string }[] = [
		{ key: 'warmer', label: 'You liked more (+1.0+)', color: 'var(--vermilion)' },
		{ key: 'same', label: 'About the same', color: 'var(--ink-muted)' },
		{ key: 'harsher', label: 'You liked less (−1.0−)', color: 'var(--cobalt)' }
	];
</script>

<div class="crowd-controls control-strip">
	<div class="tab-group" role="group" aria-label="Timeframe">
		<span class="tab-label">Show</span>
		<button class="tab-btn" aria-pressed={scope === 'all'} onclick={() => (scope = 'all')}>
			All 11 yrs
		</button>
		<button class="tab-btn" aria-pressed={scope === '2026'} onclick={() => (scope = '2026')}>
			2026 only
		</button>
	</div>
	<span class="mono season-note">TV shows use season-specific IMDb scores</span>
</div>

<div class="crowd-grid">
	<!-- Left: You vs IMDb Scatter -->
	<div class="scatter-col">
		<div class="scatter-readout">
			{#if hoveredEntry}
				<a
					class="serif sc-title"
					href={imdbUrl(hoveredEntry.tconst)}
					target="_blank"
					rel="noreferrer"
				>
					{hoveredEntry.title}
				</a>
				<span class="mono sc-meta">
					You {fmtRating(hoveredEntry.rating)} · IMDb{hoveredEntry.imdb_is_season &&
					hoveredEntry.season
						? ` S${hoveredEntry.season}`
						: ''}
					{fmtRating(hoveredEntry.imdb)}
					<strong style:color={diffColor(hoveredEntry.imdb_diff)}>
						({fmtDiff(hoveredEntry.imdb_diff)})
					</strong>
				</span>
			{:else}
				<span class="mono sc-kicker">
					{scatterEntries.length.toLocaleString()} titles · avg gap
					{fmtDiff(jpmdb.meta.overall_diff_mean)}
				</span>
				<span class="mono sc-hint">Hover any dot</span>
			{/if}
		</div>

		<svg
			bind:this={svgEl}
			viewBox="0 0 {W} {H}"
			class="scatter-svg"
			role="img"
			aria-label="Scatter plot comparing your score to IMDb"
			onpointermove={handlePointerMove}
			onpointerleave={() => (hoveredEntry = null)}
		>
			{#each [2, 4, 6, 8, 10] as t}
				<line
					x1={PAD.left}
					x2={W - PAD.right}
					y1={yPos(t)}
					y2={yPos(t)}
					stroke="var(--rule)"
					stroke-dasharray="2 4"
				/>
				<text x={PAD.left - 10} y={yPos(t) + 3.5} text-anchor="end" class="axis-label">
					{t}
				</text>

				<line
					x1={xPos(t)}
					x2={xPos(t)}
					y1={PAD.top}
					y2={H - PAD.bottom}
					stroke="var(--rule)"
					stroke-dasharray="2 4"
				/>
				<text x={xPos(t)} y={H - PAD.bottom + 18} text-anchor="middle" class="axis-label">
					{t}
				</text>
			{/each}

			<!-- Exact agreement diagonal -->
			<line
				x1={xPos(1.5)}
				y1={yPos(1.5)}
				x2={xPos(9.8)}
				y2={yPos(9.8)}
				stroke="var(--ink-faint)"
				stroke-width="1.2"
				stroke-dasharray="5 5"
			/>

			<text x={xPos(3.2)} y={yPos(8.7)} class="callout-label" fill="var(--vermilion)">
				You liked it more
			</text>
			<text x={xPos(7.0)} y={yPos(2.2)} class="callout-label" fill="var(--cobalt)">
				You liked it less
			</text>

			<!-- Scatter points with interactive legend highlighting -->
			<g>
				{#each scatterEntries as e (e.id)}
					{#if e.imdb !== null}
						{const matches = $derived(!activeBucket || diffBucket(e.imdb_diff) === activeBucket)}
						<circle
							cx={xPos(e.imdb)}
							cy={yPos(e.rating)}
							r={activeBucket && matches
								? scope === '2026'
									? 4.2
									: 2.9
								: scope === '2026'
									? 3.3
									: 2.3}
							fill={diffColor(e.imdb_diff)}
							opacity={activeBucket
								? matches
									? 0.92
									: 0.06
								: scope === '2026'
									? 0.72
									: 0.42}
						/>
					{/if}
				{/each}
			</g>

			{#if hoveredEntry && hoveredEntry.imdb !== null}
				<circle
					cx={xPos(hoveredEntry.imdb)}
					cy={yPos(hoveredEntry.rating)}
					r="6.5"
					fill="none"
					stroke={diffColor(hoveredEntry.imdb_diff)}
					stroke-width="2.2"
				/>
			{/if}

			<text x={PAD.left + innerW / 2} y={H - 6} text-anchor="middle" class="axis-label">
				IMDb score →
			</text>
			<text
				x={14}
				y={PAD.top + innerH / 2}
				text-anchor="middle"
				transform="rotate(-90, 14, {PAD.top + innerH / 2})"
				class="axis-label"
			>
				Your score →
			</text>
		</svg>

		<!-- Interactive Hover-to-Highlight Legend -->
		<div class="legend-bar">
			<div class="legend" role="group" aria-label="Highlight agreement level">
				{#each BUCKETS as b}
					<button
						type="button"
						class={[
							'legend-btn',
							activeBucket === b.key && 'is-active',
							activeBucket !== null && activeBucket !== b.key && 'is-dim'
						]}
						aria-pressed={pinnedBucket === b.key}
						onpointerenter={() => (hoveredBucket = b.key)}
						onpointerleave={() => (hoveredBucket = null)}
						onclick={() => togglePin(b.key)}
					>
						<span class="swatch" style:background={b.color}></span>
						<span>{b.label}</span>
					</button>
				{/each}
			</div>
		</div>
	</div>

	<!-- Right: Your Biggest Hot Takes -->
	<div class="extremes-col">
		<div class="extremes-head">
			<span class="mono ext-kicker">Your biggest hot takes</span>
			<div class="tab-group" role="group" aria-label="Hot take direction">
				<button
					class="tab-btn"
					aria-pressed={extremeTab === 'loves'}
					onclick={() => (extremeTab = 'loves')}
				>
					Loved more
				</button>
				<button
					class="tab-btn"
					aria-pressed={extremeTab === 'pans'}
					onclick={() => (extremeTab = 'pans')}
				>
					Liked less
				</button>
			</div>
		</div>

		<ol class="extremes-list">
			{#each activeExtremes as item (item.id)}
				{const pct = $derived(Math.min(100, (Math.abs(item.diff) / maxAbsDiff) * 100))}
				<li class="extreme-row">
					<div class="extreme-top">
						<div class="extreme-title-wrap">
							<a
								class="serif extreme-title"
								href={imdbUrl(item.tconst)}
								target="_blank"
								rel="noreferrer"
							>
								{item.title}
							</a>
							<span
								class={['mono', 'extreme-year', item.watched_year === 2026 && 'is-2026']}
							>
								{item.watched_year}
							</span>
						</div>
						<div class="mono extreme-nums">
							<span class="num-you">{fmtRating(item.rating)}</span>
							<span class="num-sep">vs</span>
							<span class="num-imdb">{fmtRating(item.imdb)}</span>
							<span
								class="num-diff"
								style:color={item.diff >= 0 ? 'var(--vermilion)' : 'var(--cobalt)'}
							>
								{fmtDiff(item.diff)}
							</span>
						</div>
					</div>
					<div class="bar-track">
						<div
							class="bar-fill"
							style:width="{pct}%"
							style:background={item.diff >= 0 ? 'var(--vermilion)' : 'var(--cobalt)'}
						></div>
					</div>
				</li>
			{/each}
		</ol>
	</div>
</div>

<style>
	.season-note {
		font-size: 0.7rem;
		color: var(--ink-faint);
	}

	.scatter-col,
	.extremes-col {
		min-width: 0;
	}

	.crowd-grid {
		display: grid;
		grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
		gap: 2.5rem;
		align-items: start;
	}

	@media (max-width: 900px) {
		.scatter-col,
	.extremes-col {
		min-width: 0;
	}

	.crowd-grid {
			grid-template-columns: 1fr;
			gap: 2.25rem;
		}
	}

	.scatter-readout {
		display: flex;
		flex-wrap: wrap;
		justify-content: space-between;
		align-items: baseline;
		gap: 0.35rem 1rem;
		min-height: 1.85rem;
		margin-bottom: 0.45rem;
	}

	.sc-kicker {
		font-size: 0.72rem;
		color: var(--ink-muted);
	}

	.sc-hint {
		font-size: 0.68rem;
		text-transform: uppercase;
		letter-spacing: 0.08em;
		color: var(--ink-faint);
	}

	.sc-title {
		font-size: 1.05rem;
		font-weight: 500;
	}

	.sc-meta {
		font-size: 0.76rem;
		color: var(--ink-muted);
	}

	.scatter-svg {
		width: 100%;
		height: auto;
		display: block;
		cursor: crosshair;
	}

	.legend-bar {
		margin-top: 0.75rem;
		padding-top: 0.75rem;
		border-top: 1px solid var(--rule);
	}

	.extremes-head {
		display: flex;
		flex-wrap: wrap;
		justify-content: space-between;
		align-items: baseline;
		gap: 0.5rem 1rem;
		padding-bottom: 0.65rem;
		margin-bottom: 0.9rem;
		border-bottom: 1px solid var(--rule);
	}

	.ext-kicker {
		font-size: 0.72rem;
		letter-spacing: 0.1em;
		text-transform: uppercase;
		color: var(--ink);
	}

	.extremes-list {
		list-style: none;
		margin: 0;
		padding: 0;
		display: flex;
		flex-direction: column;
		gap: 0.78rem;
	}

	.extreme-row {
		display: flex;
		flex-direction: column;
		gap: 0.28rem;
	}

	.extreme-top {
		display: flex;
		justify-content: space-between;
		align-items: baseline;
		gap: 0.75rem;
	}

	.extreme-title-wrap {
		display: flex;
		align-items: baseline;
		gap: 0.45rem;
		min-width: 0;
	}

	.extreme-title {
		font-size: 0.98rem;
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}

	.extreme-year {
		font-size: 0.7rem;
		color: var(--ink-faint);
		flex-shrink: 0;
	}

	.extreme-year.is-2026 {
		color: var(--vermilion);
		font-weight: 600;
	}

	.extreme-nums {
		display: flex;
		align-items: baseline;
		gap: 0.32rem;
		font-size: 0.75rem;
		flex-shrink: 0;
	}

	.num-you {
		color: var(--ink);
		font-weight: 600;
	}

	.num-sep,
	.num-imdb {
		color: var(--ink-muted);
	}

	.num-diff {
		min-width: 3.1rem;
		text-align: right;
		font-weight: 600;
	}

	.bar-track {
		height: 3px;
		background: var(--rule);
		border-radius: 1.5px;
		overflow: hidden;
	}

	.bar-fill {
		height: 100%;
		border-radius: 1.5px;
		transition: width 320ms cubic-bezier(0.22, 1, 0.36, 1);
	}
</style>
