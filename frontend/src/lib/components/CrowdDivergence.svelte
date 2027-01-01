<script lang="ts">
	import { diffColor, fmtRating, fmtSigned, imdbUrl, jpmdb } from '$lib/data';
	import type { WatchEntry } from '$lib/types';

	let yearFilter = $state<number | 'all'>('all');
	let extremeTab = $state<'loves' | 'pans'>('pans');
	let hovered = $state<WatchEntry | null>(null);

	const W = 560;
	const H = 430;
	const PAD = { top: 24, right: 24, bottom: 44, left: 44 };
	const innerW = W - PAD.left - PAD.right;
	const innerH = H - PAD.top - PAD.bottom;

	const scatterEntries = $derived(
		jpmdb.entries.filter(
			(e) =>
				e.imdb != null &&
				e.imdb_diff != null &&
				(yearFilter === 'all' || e.watched_year === yearFilter)
		)
	);

	function xImdb(v: number): number {
		return PAD.left + ((v - 1.5) / 8.5) * innerW;
	}
	function yJuan(v: number): number {
		return PAD.top + ((10 - v) / 10) * innerH;
	}

	function handleScatterMove(ev: PointerEvent) {
		const svg = ev.currentTarget as SVGSVGElement;
		const rect = svg.getBoundingClientRect();
		const relX = ((ev.clientX - rect.left) / rect.width) * W;
		const relY = ((ev.clientY - rect.top) / rect.height) * H;
		let best: WatchEntry | null = null;
		let bestDist = 420;
		for (const e of scatterEntries) {
			const dx = xImdb(e.imdb ?? 7) - relX;
			const dy = yJuan(e.rating) - relY;
			const d = dx * dx + dy * dy;
			if (d < bestDist) {
				bestDist = d;
				best = e;
			}
		}
		hovered = best;
	}

	const activeExtremes = $derived(
		(extremeTab === 'loves' ? jpmdb.contrarian_loves : jpmdb.contrarian_pans)
			.filter((e) => yearFilter === 'all' || e.watched_year === yearFilter)
			.slice(0, 12)
	);

	const maxAbsDiff = $derived(
		Math.max(...activeExtremes.map((e) => Math.abs(e.diff)), 3.5)
	);
</script>

<div class="control-strip">
	<div class="tab-group" role="group" aria-label="Crowd comparison year">
		<span class="tab-label">Scope</span>
		<button
			class="tab-btn"
			aria-pressed={yearFilter === 'all'}
			onclick={() => (yearFilter = 'all')}
		>
			All Years
		</button>
		<button
			class="tab-btn"
			aria-pressed={yearFilter === 2026}
			onclick={() => (yearFilter = 2026)}
		>
			2026 Only
		</button>
		{#each [2025, 2024, 2023, 2022, 2020, 2019] as yr}
			<button
				class="tab-btn"
				aria-pressed={yearFilter === yr}
				onclick={() => (yearFilter = yr)}
			>
				{yr}
			</button>
		{/each}
	</div>

	<div class="tab-group" role="group" aria-label="Contrarian direction">
		<span class="tab-label">Extremes</span>
		<button
			class="tab-btn"
			aria-pressed={extremeTab === 'pans'}
			onclick={() => (extremeTab = 'pans')}
		>
			Harsher than IMDb
		</button>
		<button
			class="tab-btn"
			aria-pressed={extremeTab === 'loves'}
			onclick={() => (extremeTab = 'loves')}
		>
			Warmer than IMDb
		</button>
	</div>
</div>

<div class="crowd-grid">
	<!-- Left: Juan vs IMDb Scatter -->
	<div class="scatter-col">
		<div class="scatter-readout">
			{#if hovered}
				<a
					class="serif sr-title"
					href={imdbUrl(hovered.tconst)}
					target="_blank"
					rel="noreferrer"
				>
					{hovered.title}
				</a>
				<span class="mono sr-meta">
					Juan {fmtRating(hovered.rating)} · IMDb {fmtRating(hovered.imdb)}
					<strong style:color={diffColor(hovered.imdb_diff)}>
						({fmtSigned(hovered.imdb_diff)})
					</strong>
				</span>
			{:else}
				<span class="mono sr-meta">
					{scatterEntries.length.toLocaleString()} titles · mean offset {fmtSigned(jpmdb.meta.overall_diff_mean, 2)} vs IMDb
				</span>
			{/if}
		</div>

		<svg
			viewBox="0 0 {W} {H}"
			class="scatter-svg"
			role="img"
			aria-label="Scatter plot comparing Juan's rating to IMDb rating"
			onpointermove={handleScatterMove}
			onpointerleave={() => (hovered = null)}
		>
			{#each [2, 4, 6, 8, 10] as t}
				<line
					x1={PAD.left}
					x2={W - PAD.right}
					y1={yJuan(t)}
					y2={yJuan(t)}
					stroke="var(--rule)"
					stroke-dasharray="2 4"
				/>
				<text x={PAD.left - 9} y={yJuan(t) + 3.5} text-anchor="end" class="axis-label">
					{t}
				</text>
			{/each}

			{#each [2, 4, 6, 8, 10] as t}
				<line
					x1={xImdb(t)}
					x2={xImdb(t)}
					y1={PAD.top}
					y2={H - PAD.bottom}
					stroke="var(--rule)"
					stroke-dasharray="2 4"
				/>
				<text x={xImdb(t)} y={H - PAD.bottom + 18} text-anchor="middle" class="axis-label">
					{t}
				</text>
			{/each}

			<text x={W / 2} y={H - 6} text-anchor="middle" class="axis-label-faint">
				IMDb rating →
			</text>
			<text
				x={12}
				y={H / 2}
				text-anchor="middle"
				transform="rotate(-90 12 {H / 2})"
				class="axis-label-faint"
			>
				Juan’s rating →
			</text>

			<!-- y = x consensus diagonal -->
			<line
				x1={xImdb(1.5)}
				y1={yJuan(1.5)}
				x2={xImdb(9.8)}
				y2={yJuan(9.8)}
				stroke="var(--ink)"
				stroke-width="1.2"
				stroke-dasharray="4 4"
				opacity="0.45"
			/>
			<text x={xImdb(3.1)} y={yJuan(8.6)} class="callout-label" style:fill="var(--vermilion)">
				Juan warmer
			</text>
			<text
				x={xImdb(8.4)}
				y={yJuan(2.1)}
				text-anchor="end"
				class="callout-label"
				style:fill="var(--cobalt)"
			>
				Juan harsher
			</text>

			<g pointer-events="none">
				{#each scatterEntries as e (e.id)}
					<circle
						cx={xImdb(e.imdb ?? 7)}
						cy={yJuan(e.rating)}
						r={yearFilter === 'all' ? 2.5 : 4.2}
						fill={diffColor(e.imdb_diff)}
						opacity={hovered
							? hovered.id === e.id
								? 1
								: 0.2
							: yearFilter === 'all'
								? 0.44
								: 0.72}
					/>
				{/each}
			</g>

			{#if hovered}
				<circle
					cx={xImdb(hovered.imdb ?? 7)}
					cy={yJuan(hovered.rating)}
					r="7"
					fill="var(--paper)"
					stroke={diffColor(hovered.imdb_diff)}
					stroke-width="2.2"
				/>
			{/if}
		</svg>
	</div>

	<!-- Right: Contrarian Extremes Ledger -->
	<div class="extremes-col">
		<div class="extremes-kicker mono">
			{extremeTab === 'pans' ? 'Sharpest rejections vs IMDb' : 'Warmest rescues vs IMDb'}
			{#if yearFilter !== 'all'}
				· {yearFilter}
			{/if}
		</div>

		{#if activeExtremes.length === 0}
			<p class="mono empty-note">No extreme outliers (&ge;5K votes) recorded in {yearFilter}.</p>
		{:else}
			<ol class="extremes-list">
				{#each activeExtremes as item}
					{const pct = $derived(Math.min(100, (Math.abs(item.diff) / maxAbsDiff) * 100))}
					<li class="extreme-row">
						<div class="extreme-top">
							<a
								class="serif extreme-title"
								href={imdbUrl(item.tconst)}
								target="_blank"
								rel="noreferrer"
							>
								{item.title}
							</a>
							<span class={["mono", "extreme-year", item.watched_year === 2026 && "is-2026"]}>
								{item.watched_year}
							</span>
						</div>
						<div class="extreme-bar-row">
							<div class="bar-track">
								<div
									class="bar-fill"
									style:width="{pct}%"
									style:background={extremeTab === 'loves'
										? 'var(--vermilion)'
										: 'var(--cobalt)'}
								></div>
							</div>
							<span class="mono extreme-nums">
								<strong>{fmtRating(item.rating)}</strong>
								<span class="muted">vs {fmtRating(item.imdb)}</span>
								<span
									class="delta"
									style:color={extremeTab === 'loves'
										? 'var(--vermilion)'
										: 'var(--cobalt)'}
								>
									{fmtSigned(item.diff)}
								</span>
							</span>
						</div>
					</li>
				{/each}
			</ol>
		{/if}
	</div>
</div>

<style>
	.crowd-grid {
		display: grid;
		grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
		gap: 2.5rem;
		align-items: start;
	}

	@media (max-width: 860px) {
		.crowd-grid {
			grid-template-columns: 1fr;
			gap: 2rem;
		}
	}

	.scatter-readout {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		justify-content: space-between;
		gap: 0.35rem 1rem;
		min-height: 1.8rem;
		margin-bottom: 0.4rem;
	}

	.sr-title {
		font-size: 1rem;
		font-weight: 500;
	}

	.sr-meta {
		font-size: 0.74rem;
		color: var(--ink-muted);
	}

	.scatter-svg {
		display: block;
		width: 100%;
		height: auto;
		cursor: crosshair;
	}

	.extremes-kicker {
		font-size: 0.7rem;
		letter-spacing: 0.1em;
		text-transform: uppercase;
		color: var(--ink-muted);
		margin-bottom: 0.75rem;
	}

	.extremes-list {
		list-style: none;
		margin: 0;
		padding: 0;
	}

	.extreme-row {
		padding: 0.52rem 0;
		border-bottom: 1px solid var(--rule);
	}

	.extreme-row:first-child {
		border-top: 1px solid var(--rule);
	}

	.extreme-top {
		display: flex;
		align-items: baseline;
		justify-content: space-between;
		gap: 0.75rem;
		margin-bottom: 0.25rem;
	}

	.extreme-title {
		font-size: 0.98rem;
		line-height: 1.25;
	}

	.extreme-year {
		font-size: 0.7rem;
		color: var(--ink-muted);
		flex-shrink: 0;
	}

	.extreme-year.is-2026 {
		color: var(--vermilion);
		font-weight: 600;
	}

	.extreme-bar-row {
		display: grid;
		grid-template-columns: 1fr auto;
		align-items: center;
		gap: 0.85rem;
	}

	.bar-track {
		height: 4px;
		background: var(--rule);
		border-radius: 2px;
		overflow: hidden;
	}

	.bar-fill {
		height: 100%;
		border-radius: 2px;
		transition: width 420ms cubic-bezier(0.22, 1, 0.36, 1);
	}

	.extreme-nums {
		font-size: 0.72rem;
		display: inline-flex;
		align-items: baseline;
		gap: 0.45rem;
	}

	.extreme-nums .muted {
		color: var(--ink-muted);
	}

	.extreme-nums .delta {
		font-weight: 600;
		min-width: 3.1ch;
		text-align: right;
	}

	.empty-note {
		font-size: 0.78rem;
		color: var(--ink-muted);
	}
</style>
