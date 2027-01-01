<script lang="ts">
	import { fmtRating, imdbUrl, jpmdb } from '$lib/data';

	let selectedGenre = $state<string>(jpmdb.genres[0]?.genre ?? 'Documentary');
	let hoveredGenre = $state<string | null>(null);

	const activeGenreName = $derived(hoveredGenre ?? selectedGenre);
	const activeGenre = $derived(
		jpmdb.genres.find((g) => g.genre === activeGenreName) ?? jpmdb.genres[0]
	);

	// Left: clean ranked horizontal lollipop bars (zero STEM jargon)
	const GW = 540;
	const ROW_H = 31;
	const GPAD = { top: 20, right: 56, bottom: 26, left: 108 };
	const GH = GPAD.top + GPAD.bottom + jpmdb.genres.length * ROW_H;
	const gInnerW = GW - GPAD.left - GPAD.right;

	const MIN_SCORE = 5.5;
	const MAX_SCORE = 8.5;

	function gx(v: number): number {
		const c = Math.max(MIN_SCORE, Math.min(MAX_SCORE, v));
		return GPAD.left + ((c - MIN_SCORE) / (MAX_SCORE - MIN_SCORE)) * gInnerW;
	}

	function genreTone(avg: number): string {
		if (avg >= 7.45) return 'var(--vermilion)';
		if (avg >= 7.1) return 'var(--ochre)';
		if (avg >= 6.85) return 'var(--sage)';
		return 'var(--cobalt)';
	}

	// Right spotlight: clean 11-year sparkline
	const SW = 440;
	const SH = 104;
	const SPAD = { top: 14, right: 16, bottom: 22, left: 30 };
	const years = jpmdb.meta.years;

	const sparkPath = $derived.by(() => {
		if (!activeGenre) return '';
		const pts = activeGenre.yearly
			.filter((p) => p.count >= 1)
			.map((p) => {
				const idx = years.indexOf(p.year);
				const x = SPAD.left + (idx / Math.max(1, years.length - 1)) * (SW - SPAD.left - SPAD.right);
				const clamped = Math.max(4.5, Math.min(9.5, p.mean));
				const y = SPAD.top + ((9.5 - clamped) / 5) * (SH - SPAD.top - SPAD.bottom);
				return `${x.toFixed(1)},${y.toFixed(1)}`;
			});
		return pts.length > 1 ? `M${pts.join(' L')}` : '';
	});
</script>

<div class="genre-grid">
	<!-- Left: Ranked Favorite Genres -->
	<div class="rank-col">
		<div class="sub-head">
			<span class="mono sub-kicker">Average score by genre</span>
			<span class="mono sub-note">Hover or click any genre</span>
		</div>

		<svg
			viewBox="0 0 {GW} {GH}"
			class="rank-svg"
			role="img"
			aria-label="Your average score across genres from Documentary to Horror"
			onpointerleave={() => (hoveredGenre = null)}
		>
			{#each [6, 7, 8] as t}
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

			<!-- Overall average reference line -->
			<line
				x1={gx(jpmdb.meta.overall_mean)}
				x2={gx(jpmdb.meta.overall_mean)}
				y1={GPAD.top - 4}
				y2={GH - GPAD.bottom}
				stroke="var(--ink-faint)"
				stroke-dasharray="4 4"
			/>
			<text
				x={gx(jpmdb.meta.overall_mean)}
				y={GPAD.top - 8}
				text-anchor="middle"
				class="axis-label-faint"
			>
				avg {fmtRating(jpmdb.meta.overall_mean, 2)}
			</text>

			{#each jpmdb.genres as g, idx}
				{const y = $derived(GPAD.top + idx * ROW_H + ROW_H / 2)}
				{const isSel = $derived(g.genre === activeGenre.genre)}
				{const color = $derived(genreTone(g.mean))}
				<!-- svelte-ignore a11y_click_events_have_key_events -->
				<!-- svelte-ignore a11y_no_static_element_interactions -->
				<g
					class="genre-row"
					onclick={() => (selectedGenre = g.genre)}
					onpointerenter={() => (hoveredGenre = g.genre)}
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

					<!-- Clean bar from left baseline to genre average -->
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

					<!-- Score + count on the right -->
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

	<!-- Right: Personal Genre Spotlight -->
	{#if activeGenre}
		<div class="spotlight-col">
			<div class="spotlight-head">
				<div>
					<span class="mono sp-kicker">Genre spotlight</span>
					<h3 class="serif sp-name" style:color={genreTone(activeGenre.mean)}>
						{activeGenre.genre}
					</h3>
				</div>
				<div class="sp-stats mono">
					<span class="sp-big">{fmtRating(activeGenre.mean, 2)}</span>
					<span class="sp-sub">{activeGenre.count} watched</span>
				</div>
			</div>

			<div class="sp-trend">
				<span class="mono sp-label">Over the years</span>
				<svg
					viewBox="0 0 {SW} {SH}"
					class="spark-svg"
					role="img"
					aria-label="{activeGenre.genre} score by year"
				>
					{#each [5, 7, 9] as t}
						{const y = $derived(SPAD.top + ((9.5 - t) / 5) * (SH - SPAD.top - SPAD.bottom))}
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
						{const x = $derived(
							SPAD.left + (idx / Math.max(1, years.length - 1)) * (SW - SPAD.left - SPAD.right)
						)}
						{const clamped = $derived(Math.max(4.5, Math.min(9.5, pt.mean)))}
						{const y = $derived(
							SPAD.top + ((9.5 - clamped) / 5) * (SH - SPAD.top - SPAD.bottom)
						)}
						<circle cx={x} cy={y} r="3" fill={genreTone(activeGenre.mean)} />
						{#if idx % 2 === 0 || pt.year === 2026}
							<text x={x} y={SH - 4} text-anchor="middle" class="axis-label-faint">
								{pt.year === 2016 || pt.year === 2026 ? pt.year : `'${String(pt.year).slice(2)}`}
							</text>
						{/if}
					{/each}
				</svg>
			</div>

			{#if activeGenre.top_titles.length > 0}
				<div class="sp-favorites">
					<span class="mono sp-label">Your top {activeGenre.genre.toLowerCase()} picks</span>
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
									{item.watched_year}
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
		.rank-col,
	.spotlight-col {
		min-width: 0;
	}

	.genre-grid {
			grid-template-columns: 1fr;
			gap: 2rem;
		}
	}

	.sub-head {
		display: flex;
		flex-wrap: wrap;
		justify-content: space-between;
		align-items: baseline;
		gap: 0.4rem 1rem;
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

	.sub-note {
		font-size: 0.72rem;
		color: var(--ink-muted);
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
		display: flex;
		flex-direction: column;
		gap: 1.4rem;
	}

	.spotlight-head {
		display: flex;
		justify-content: space-between;
		align-items: baseline;
		gap: 1rem;
		padding-bottom: 1rem;
		border-bottom: 1px solid var(--rule);
	}

	.sp-kicker {
		display: block;
		font-size: 0.68rem;
		letter-spacing: 0.12em;
		text-transform: uppercase;
		color: var(--ink-faint);
		margin-bottom: 0.2rem;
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

	.sp-label {
		display: block;
		font-size: 0.68rem;
		letter-spacing: 0.1em;
		text-transform: uppercase;
		color: var(--ink-muted);
		margin-bottom: 0.55rem;
	}

	.spark-svg {
		width: 100%;
		height: auto;
		display: block;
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
		align-items: baseline;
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
		min-width: 0;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.fav-meta {
		display: flex;
		align-items: baseline;
		gap: 0.65rem;
		font-size: 0.74rem;
		color: var(--ink-muted);
		flex-shrink: 0;
	}

	.fav-meta strong {
		font-size: 0.84rem;
	}
</style>
