<script lang="ts">
	import { fmtRating, fmtSigned, jpmdb, smoothPath } from '$lib/data';
	import type { GenreProfile } from '$lib/types';

	let activeGenreName = $state<string>(jpmdb.genres[0]?.genre ?? 'Documentary');
	let hoveredYear = $state<number | null>(null);

	const activeGenre: GenreProfile = $derived(
		jpmdb.genres.find((g) => g.genre === activeGenreName) ?? jpmdb.genres[0]
	);

	const activeYearSummary = $derived(
		jpmdb.yearly.find((y) => y.year === (hoveredYear ?? 2026)) ??
			jpmdb.yearly[jpmdb.yearly.length - 1]
	);

	// Left: Genre Temperature range plot
	const GW = 540;
	const ROW_H = 26;
	const GPAD = { top: 22, right: 56, bottom: 26, left: 102 };
	const GH = GPAD.top + jpmdb.genres.length * ROW_H + GPAD.bottom;
	const gInnerW = GW - GPAD.left - GPAD.right;

	function gx(rating: number): number {
		return GPAD.left + ((rating - 3) / 7) * gInnerW;
	}

	function genreTone(mean: number): string {
		if (mean >= 7.45) return 'var(--vermilion)';
		if (mean >= 7.0) return 'var(--ochre)';
		if (mean >= 6.65) return 'var(--sage)';
		return 'var(--cobalt)';
	}

	// Sparkline for selected genre
	const SW = 540;
	const SH = 74;
	const SPAD = { top: 12, right: 16, bottom: 18, left: 28 };
	const years = jpmdb.meta.years;
	const genreSparkPath = $derived.by(() => {
		const pts: [number, number][] = activeGenre.yearly.map((pt) => {
			const idx = years.indexOf(pt.year);
			const x = SPAD.left + (idx / (years.length - 1)) * (SW - SPAD.left - SPAD.right);
			const clamped = Math.max(4.5, Math.min(9.5, pt.mean));
			const y = SPAD.top + ((9.5 - clamped) / 5) * (SH - SPAD.top - SPAD.bottom);
			return [x, y];
		});
		return smoothPath(pts, 0.2);
	});

	// Right: Annual Ridgeline Distributions (2016-2026)
	const RW = 540;
	const RSTEP = 38;
	const RPAD = { top: 48, right: 24, bottom: 32, left: 52 };
	const RH = RPAD.top + jpmdb.rating_histograms.length * RSTEP + RPAD.bottom;
	const rInnerW = RW - RPAD.left - RPAD.right;

	function rx(binIdx: number): number {
		// bin 0..9 -> center at 0.5..9.5 on 0..10 scale
		return RPAD.left + ((binIdx + 0.5) / 10) * rInnerW;
	}

	const ridges = jpmdb.rating_histograms.map((hist, rowIdx) => {
		const baseY = RPAD.top + rowIdx * RSTEP + 24;
		const total = hist.bins.reduce((a, b) => a + b, 0) || 1;
		const maxShare = Math.max(...hist.bins.map((b) => b / total), 0.24);
		const peakHeight = 48;

		const pts: [number, number][] = [[RPAD.left, baseY]];
		hist.bins.forEach((cnt, bIdx) => {
			const share = cnt / total;
			const h = (share / maxShare) * peakHeight;
			pts.push([rx(bIdx), baseY - h]);
		});
		pts.push([RW - RPAD.right, baseY]);

		const curve = smoothPath(pts, 0.2);
		const fillPath = `${curve} L ${(RW - RPAD.right).toFixed(1)} ${baseY.toFixed(1)} L ${RPAD.left.toFixed(1)} ${baseY.toFixed(1)} Z`;
		const summary = jpmdb.yearly.find((y) => y.year === hist.year)!;
		const meanX = RPAD.left + (summary.mean / 10) * rInnerW;
		return {
			year: hist.year,
			baseY,
			curve,
			fillPath,
			meanX,
			mean: summary.mean
		};
	});
</script>

<div class="spectrum-grid">
	<!-- Left: Genre Temperature -->
	<div class="spec-col">
		<div class="spec-head">
			<span class="panel-kicker mono">Genre temperature · mean &amp; ±1 SD</span>
			<span class="mono spec-sub">n &ge; 40 titles</span>
		</div>

		<svg
			viewBox="0 0 {GW} {GH}"
			class="spec-svg"
			role="img"
			aria-label="Genre rating means and standard deviations"
		>
			{#each [4, 5, 6, 7, 8, 9, 10] as t}
				<line
					x1={gx(t)}
					x2={gx(t)}
					y1={GPAD.top - 6}
					y2={GH - GPAD.bottom}
					stroke="var(--rule)"
					stroke-dasharray={t === 7 ? 'none' : '2 4'}
				/>
				<text x={gx(t)} y={GH - 8} text-anchor="middle" class="axis-label">
					{t}
				</text>
			{/each}

			<!-- Overall mean vertical guide -->
			<line
				x1={gx(jpmdb.meta.overall_mean)}
				x2={gx(jpmdb.meta.overall_mean)}
				y1={GPAD.top - 8}
				y2={GH - GPAD.bottom}
				stroke="var(--ink-faint)"
				stroke-dasharray="4 4"
			/>

			{#each jpmdb.genres as g, idx}
				{const y = $derived(GPAD.top + idx * ROW_H + ROW_H / 2)}
				{const isSel = $derived(g.genre === activeGenre.genre)}
				{const lo = $derived(Math.max(3, g.mean - g.std))}
				{const hi = $derived(Math.min(10, g.mean + g.std))}
				{const color = $derived(genreTone(g.mean))}
				<!-- svelte-ignore a11y_click_events_have_key_events -->
				<!-- svelte-ignore a11y_no_static_element_interactions -->
				<g
					class="genre-row"
					onclick={() => (activeGenreName = g.genre)}
					onpointerenter={() => (activeGenreName = g.genre)}
				>
					<rect
						x="0"
						y={y - ROW_H / 2}
						width={GW}
						height={ROW_H}
						fill={isSel ? 'var(--paper-wash)' : 'transparent'}
					/>
					<text
						x={GPAD.left - 10}
						y={y + 3.5}
						text-anchor="end"
						class="axis-label"
						style:fill={isSel ? 'var(--ink)' : 'var(--ink-muted)'}
						style:font-weight={isSel ? '600' : '400'}
					>
						{g.genre}
					</text>

					<!-- ±1 SD whisker -->
					<line
						x1={gx(lo)}
						x2={gx(hi)}
						y1={y}
						y2={y}
						stroke={color}
						stroke-width={isSel ? 2.4 : 1.5}
						opacity={isSel ? 0.85 : 0.4}
					/>
					<!-- Mean dot -->
					<circle
						cx={gx(g.mean)}
						cy={y}
						r={isSel ? 5.2 : 3.8}
						fill={color}
						stroke="var(--paper)"
						stroke-width="1.3"
					/>
					<!-- Mean + count readout -->
					<text
						x={GW - 4}
						y={y + 3.5}
						text-anchor="end"
						class="axis-label"
						style:fill={isSel ? 'var(--ink)' : 'var(--ink-muted)'}
					>
						{fmtRating(g.mean, 2)}
					</text>
				</g>
			{/each}
		</svg>

		<!-- Selected genre 11-year trajectory -->
		<div class="genre-detail">
			<div class="gd-top">
				<span class="serif gd-name">{activeGenre.genre}</span>
				<span class="mono gd-meta">
					{activeGenre.count} watches · mean {fmtRating(activeGenre.mean, 2)} · σ {fmtRating(activeGenre.std, 2)} · vs IMDb {fmtSigned(activeGenre.mean_diff, 2)}
				</span>
			</div>
			<svg viewBox="0 0 {SW} {SH}" class="spark-svg" aria-label="{activeGenre.genre} yearly trend">
				<line
					x1={SPAD.left}
					x2={SW - SPAD.right}
					y1={SPAD.top + ((9.5 - 7) / 5) * (SH - SPAD.top - SPAD.bottom)}
					y2={SPAD.top + ((9.5 - 7) / 5) * (SH - SPAD.top - SPAD.bottom)}
					stroke="var(--rule)"
					stroke-dasharray="2 3"
				/>
				<text x={SPAD.left - 6} y={SPAD.top + 4} text-anchor="end" class="axis-label-faint">9</text>
				<text x={SPAD.left - 6} y={SH - SPAD.bottom} text-anchor="end" class="axis-label-faint">5</text>
				<path
					d={genreSparkPath}
					fill="none"
					stroke={genreTone(activeGenre.mean)}
					stroke-width="2"
				/>
				{#each activeGenre.yearly as pt}
					{const idx = $derived(years.indexOf(pt.year))}
					{const x = $derived(SPAD.left + (idx / (years.length - 1)) * (SW - SPAD.left - SPAD.right))}
					{const clamped = $derived(Math.max(4.5, Math.min(9.5, pt.mean)))}
					{const y = $derived(SPAD.top + ((9.5 - clamped) / 5) * (SH - SPAD.top - SPAD.bottom))}
					<circle cx={x} cy={y} r="2.6" fill={genreTone(activeGenre.mean)} />
					{#if idx % 2 === 0 || pt.year === 2026}
						<text x={x} y={SH - 3} text-anchor="middle" class="axis-label-faint">
							’{String(pt.year).slice(2)}
						</text>
					{/if}
				{/each}
			</svg>
		</div>
	</div>

	<!-- Right: Annual Distribution Ridgeline -->
	<div class="spec-col">
		<div class="spec-head">
			<span class="panel-kicker mono">Annual shape · rating distributions</span>
			<span class="mono spec-sub">
				{activeYearSummary.year} · μ {fmtRating(activeYearSummary.mean, 2)} · σ {fmtRating(activeYearSummary.std, 2)}
			</span>
		</div>

		<svg
			viewBox="0 0 {RW} {RH}"
			class="spec-svg"
			role="img"
			aria-label="Ridgeline distributions of Juan's annual ratings from 2016 to 2026"
		>
			{#each [0, 2, 4, 6, 8, 10] as t}
				{const x = $derived(RPAD.left + (t / 10) * rInnerW)}
				<line
					x1={x}
					x2={x}
					y1={RPAD.top - 16}
					y2={RH - RPAD.bottom}
					stroke="var(--rule)"
					stroke-dasharray="2 4"
				/>
				<text x={x} y={RH - 10} text-anchor="middle" class="axis-label">
					{t}
				</text>
			{/each}

			{#each ridges as r}
				{const isActive = $derived(r.year === activeYearSummary.year)}
				{const isLatest = $derived(r.year === 2026)}
				<!-- svelte-ignore a11y_no_static_element_interactions -->
				<g
					class="ridge-row"
					onpointerenter={() => (hoveredYear = r.year)}
					onpointerleave={() => (hoveredYear = null)}
				>
					<path
						d={r.fillPath}
						fill={isLatest || isActive ? 'var(--vermilion)' : 'var(--ink)'}
						opacity={isActive ? 0.28 : isLatest ? 0.18 : 0.08}
					/>
					<path
						d={r.curve}
						fill="none"
						stroke={isLatest || isActive ? 'var(--vermilion)' : 'var(--ink)'}
						stroke-width={isActive ? 2.1 : 1.2}
						opacity={isActive ? 1 : 0.62}
					/>
					<!-- Annual mean tick -->
					<line
						x1={r.meanX}
						x2={r.meanX}
						y1={r.baseY - 10}
						y2={r.baseY + 2}
						stroke={isLatest || isActive ? 'var(--vermilion)' : 'var(--ink)'}
						stroke-width="2"
					/>
					<text
						x={RPAD.left - 10}
						y={r.baseY + 2}
						text-anchor="end"
						class="axis-label"
						style:fill={isLatest || isActive ? 'var(--vermilion)' : 'var(--ink-muted)'}
						style:font-weight={isLatest || isActive ? '600' : '400'}
					>
						{r.year}
					</text>
				</g>
			{/each}
		</svg>

		<div class="ridge-foot">
			<span class="mono rf-label">{activeYearSummary.year} poles</span>
			<span class="serif rf-items">
				High: <em>{activeYearSummary.peak.title}</em> ({fmtRating(activeYearSummary.peak.rating)})
				&nbsp;·&nbsp;
				Low: <em>{activeYearSummary.trough.title}</em> ({fmtRating(activeYearSummary.trough.rating)})
			</span>
		</div>
	</div>
</div>

<style>
	.spectrum-grid {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 2.5rem;
		align-items: start;
	}

	@media (max-width: 860px) {
		.spectrum-grid {
			grid-template-columns: 1fr;
			gap: 2.25rem;
		}
	}

	.spec-head {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		justify-content: space-between;
		gap: 0.35rem 1rem;
		padding-bottom: 0.5rem;
		margin-bottom: 0.5rem;
		border-bottom: 1px solid var(--rule);
	}

	.panel-kicker {
		font-size: 0.7rem;
		letter-spacing: 0.1em;
		text-transform: uppercase;
		color: var(--ink-muted);
	}

	.spec-sub {
		font-size: 0.72rem;
		color: var(--ink);
	}

	.spec-svg,
	.spark-svg {
		display: block;
		width: 100%;
		height: auto;
	}

	.genre-row,
	.ridge-row {
		cursor: pointer;
	}

	.genre-detail,
	.ridge-foot {
		margin-top: 0.9rem;
		padding-top: 0.75rem;
		border-top: 1px solid var(--rule);
	}

	.gd-top {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		justify-content: space-between;
		gap: 0.3rem 1rem;
		margin-bottom: 0.35rem;
	}

	.gd-name {
		font-size: 1.05rem;
		font-weight: 500;
	}

	.gd-meta {
		font-size: 0.72rem;
		color: var(--ink-muted);
	}

	.ridge-foot {
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
	}

	.rf-label {
		font-size: 0.68rem;
		letter-spacing: 0.1em;
		text-transform: uppercase;
		color: var(--vermilion);
	}

	.rf-items {
		font-size: 0.95rem;
		color: var(--ink-muted);
	}

	.rf-items em {
		color: var(--ink);
	}
</style>
