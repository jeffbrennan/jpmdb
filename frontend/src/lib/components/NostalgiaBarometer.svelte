<script lang="ts">
	import { fmtRating, fmtSigned, jpmdb, smoothPath } from '$lib/data';
	import type { DecadeCell } from '$lib/types';

	let hoveredYear = $state<number | null>(null);
	let hoveredCell = $state<DecadeCell | null>(null);
	let hoveredAge = $state<number | null>(null);

	const yearly = jpmdb.yearly;
	const years = jpmdb.meta.years;
	const activeYear = $derived(
		yearly.find((y) => y.year === hoveredYear) ?? yearly[yearly.length - 1]
	);

	// Top chart: New Release vs Nostalgia mean trajectory (2016-2026)
	const W = 1120;
	const H = 310;
	const PAD = { top: 34, right: 36, bottom: 42, left: 42 };
	const innerW = W - PAD.left - PAD.right;
	const innerH = H - PAD.top - PAD.bottom;

	function xYear(i: number): number {
		return PAD.left + (i / (years.length - 1)) * innerW;
	}

	const yMin = 4.0;
	const yMax = 8.5;
	function yVal(v: number): number {
		return PAD.top + ((yMax - v) / (yMax - yMin)) * innerH;
	}

	const newPts: [number, number][] = yearly.map((y, i) => [xYear(i), yVal(y.new_mean ?? 7)]);
	const nostPts: [number, number][] = yearly.map((y, i) => [xYear(i), yVal(y.nostalgia_mean ?? 6.5)]);
	const newLine = smoothPath(newPts, 0.18);
	const nostLine = smoothPath(nostPts, 0.18);

	// Shaded crossover segments between consecutive years
	const gapPolygons = yearly.slice(0, -1).map((y0, i) => {
		const y1 = yearly[i + 1];
		const n0 = y0.new_mean ?? 7;
		const n1 = y1.new_mean ?? 7;
		const o0 = y0.nostalgia_mean ?? 6.5;
		const o1 = y1.nostalgia_mean ?? 6.5;
		const x0 = xYear(i);
		const x1 = xYear(i + 1);
		const nostLeads = o0 + o1 > n0 + n1;
		return {
			d: `M ${x0.toFixed(1)} ${yVal(n0).toFixed(1)} L ${x1.toFixed(1)} ${yVal(n1).toFixed(1)} L ${x1.toFixed(1)} ${yVal(o1).toFixed(1)} L ${x0.toFixed(1)} ${yVal(o0).toFixed(1)} Z`,
			fill: nostLeads ? 'var(--ochre)' : 'var(--vermilion)',
			opacity: nostLeads ? 0.22 : 0.11
		};
	});

	// Bottom-left: Release Age curve (0..65 yrs)
	const AW = 530;
	const AH = 285;
	const APAD = { top: 24, right: 20, bottom: 38, left: 38 };
	const aInnerW = AW - APAD.left - APAD.right;
	const aInnerH = AH - APAD.top - APAD.bottom;

	function xAge(age: number): number {
		return APAD.left + (Math.min(65, Math.max(0, age)) / 65) * aInnerW;
	}
	function yAgeRating(r: number): number {
		return APAD.top + ((10 - r) / 10) * aInnerH;
	}

	const ageEntries = jpmdb.entries.filter(
		(e) => e.release_age != null && e.release_age >= 0 && e.release_age <= 65
	);
	const ageCurvePath = smoothPath(
		jpmdb.age_curve.map((p) => [xAge(p.age), yAgeRating(p.smoothed_rating)]),
		0.2
	);
	const activeAgePoint = $derived(
		hoveredAge != null
			? jpmdb.age_curve.reduce((best, p) =>
					Math.abs(p.age - hoveredAge!) < Math.abs(best.age - hoveredAge!) ? p : best
				)
			: null
	);

	// Bottom-right: Decade Raid Matrix (watched_year x release_decade)
	const decades = [1940, 1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020];
	const MW = 530;
	const MH = 285;
	const MPAD = { top: 24, right: 16, bottom: 36, left: 52 };
	const mInnerW = MW - MPAD.left - MPAD.right;
	const mInnerH = MH - MPAD.top - MPAD.bottom;

	const maxCellCount = Math.max(...jpmdb.decade_matrix.map((c) => c.count), 1);

	function mxYear(yr: number): number {
		const idx = years.indexOf(yr);
		return MPAD.left + (idx / (years.length - 1)) * mInnerW;
	}
	function myDecade(dec: number): number {
		const idx = decades.indexOf(dec);
		return MPAD.top + ((decades.length - 1 - idx) / (decades.length - 1)) * mInnerH;
	}
	function cellRadius(count: number): number {
		return 2.6 + Math.sqrt(count / maxCellCount) * 11.5;
	}
	function ratingHeatColor(mean: number): string {
		if (mean >= 7.8) return 'var(--vermilion)';
		if (mean >= 7.0) return 'var(--ochre)';
		if (mean >= 6.0) return 'var(--sage)';
		return 'var(--cobalt)';
	}

	function handleAgeMove(ev: PointerEvent) {
		const svg = ev.currentTarget as SVGSVGElement;
		const rect = svg.getBoundingClientRect();
		const relX = ((ev.clientX - rect.left) / rect.width) * AW;
		if (relX < APAD.left || relX > AW - APAD.right) {
			hoveredAge = null;
			return;
		}
		hoveredAge = Math.round(((relX - APAD.left) / aInnerW) * 65);
	}
</script>

<div class="nostalgia-readout">
	<span class="mono nr-year">{activeYear.year}</span>
	<div class="nr-stats mono">
		<span>
			<i class="swatch" style:background="var(--vermilion)"></i>
			New (≤1 yr): {Math.round(activeYear.new_share * 100)}% · <strong>{fmtRating(activeYear.new_mean, 2)}</strong>
		</span>
		<span>
			<i class="swatch" style:background="var(--ochre)"></i>
			Nostalgia (16+ yrs): {Math.round(activeYear.nostalgia_share * 100)}% · <strong>{fmtRating(activeYear.nostalgia_mean, 2)}</strong>
		</span>
		<span>
			Nostalgia delta:
			<strong
				style:color={(activeYear.nostalgia_mean ?? 0) > (activeYear.new_mean ?? 0)
					? 'var(--ochre)'
					: 'var(--vermilion)'}
			>
				{fmtSigned((activeYear.nostalgia_mean ?? 0) - (activeYear.new_mean ?? 0), 2)}
			</strong>
		</span>
	</div>
</div>

<!-- Top Plate: The 2026 Inversion -->
<div class="inversion-wrap">
	<svg
		viewBox="0 0 {W} {H}"
		class="wide-svg"
		role="img"
		aria-label="New releases versus nostalgia mean ratings from 2016 to 2026"
	>
		{#each [4, 5, 6, 7, 8] as t}
			<line
				x1={PAD.left}
				x2={W - PAD.right}
				y1={yVal(t)}
				y2={yVal(t)}
				stroke="var(--rule)"
				stroke-dasharray="2 4"
			/>
			<text x={PAD.left - 10} y={yVal(t) + 3.5} text-anchor="end" class="axis-label">
				{t}
			</text>
		{/each}

		{#each gapPolygons as poly}
			<path d={poly.d} fill={poly.fill} opacity={poly.opacity} />
		{/each}

		<path
			d={newLine}
			fill="none"
			stroke="var(--vermilion)"
			stroke-width="2.4"
			class="draw-line"
			style="--path-len: 1500"
		/>
		<path
			d={nostLine}
			fill="none"
			stroke="var(--ochre)"
			stroke-width="2.4"
			class="draw-line"
			style="--path-len: 1500"
		/>

		{#each yearly as y, i}
			{const x = $derived(xYear(i))}
			{const yN = $derived(yVal(y.new_mean ?? 7))}
			{const yO = $derived(yVal(y.nostalgia_mean ?? 6.5))}
			{const isActive = $derived(y.year === activeYear.year)}
			{const colW = $derived(innerW / (years.length - 1))}
			<!-- svelte-ignore a11y_no_static_element_interactions -->
			<g
				onpointerenter={() => (hoveredYear = y.year)}
				onpointerleave={() => (hoveredYear = null)}
				style="cursor: pointer"
			>
				<rect x={x - colW / 2} y={PAD.top} width={colW} height={innerH} fill="transparent" />
				{#if isActive}
					<line
						x1={x}
						x2={x}
						y1={PAD.top}
						y2={H - PAD.bottom}
						stroke="var(--ink)"
						opacity="0.22"
					/>
				{/if}
				<circle
					cx={x}
					cy={yN}
					r={isActive ? 5.5 : 3.5}
					fill="var(--vermilion)"
					stroke="var(--paper)"
					stroke-width="1.5"
				/>
				<circle
					cx={x}
					cy={yO}
					r={isActive ? 5.5 : 3.5}
					fill="var(--ochre)"
					stroke="var(--paper)"
					stroke-width="1.5"
				/>
				<text
					x={x}
					y={H - PAD.bottom + 20}
					text-anchor="middle"
					class="axis-label"
					style:fill={isActive ? 'var(--ink)' : 'var(--ink-muted)'}
				>
					{y.year}
				</text>
				<text
					x={x}
					y={H - PAD.bottom + 34}
					text-anchor="middle"
					class="axis-label-faint"
				>
					{Math.round(y.nostalgia_share * 100)}% old
				</text>
			</g>
		{/each}

		<!-- Editorial callouts directly on the canvas -->
		<text x={xYear(3)} y={yVal(4.51) + 18} text-anchor="middle" class="callout-label">
			2019 bad-movie slump · 4.51
		</text>
		<text
			x={xYear(10) - 8}
			y={yVal(7.41) - 13}
			text-anchor="end"
			class="callout-label"
			style:fill="var(--ochre)"
		>
			2026 inversion · Nostalgia 7.41 (+0.79)
		</text>
		<text
			x={xYear(10) - 8}
			y={yVal(6.62) + 18}
			text-anchor="end"
			class="callout-meta"
			style:fill="var(--vermilion)"
		>
			New releases 6.62
		</text>
	</svg>
</div>

<!-- Bottom Paired Sub-Plates -->
<div class="sub-grid">
	<div class="sub-panel">
		<div class="sub-head">
			<span class="panel-kicker mono">Rating by film age (0–65 years)</span>
			<span class="mono sub-readout">
				{#if activeAgePoint}
					{activeAgePoint.age} yrs old · avg {fmtRating(activeAgePoint.smoothed_rating, 2)} (n={activeAgePoint.count})
				{:else}
					Median age watched: {jpmdb.meta.median_release_age} yr
				{/if}
			</span>
		</div>
		<svg
			viewBox="0 0 {AW} {AH}"
			class="sub-svg"
			role="img"
			aria-label="Rating curve by release age from 0 to 65 years"
			onpointermove={handleAgeMove}
			onpointerleave={() => (hoveredAge = null)}
		>
			{#each [2, 4, 6, 8, 10] as t}
				<line
					x1={APAD.left}
					x2={AW - APAD.right}
					y1={yAgeRating(t)}
					y2={yAgeRating(t)}
					stroke="var(--rule)"
					stroke-dasharray="2 4"
				/>
				<text x={APAD.left - 8} y={yAgeRating(t) + 3.5} text-anchor="end" class="axis-label">
					{t}
				</text>
			{/each}

			{#each [0, 10, 20, 30, 40, 50, 60] as ageTick}
				<text
					x={xAge(ageTick)}
					y={AH - APAD.bottom + 18}
					text-anchor="middle"
					class="axis-label"
				>
					{ageTick === 0 ? 'New' : `${ageTick}y`}
				</text>
			{/each}

			<g pointer-events="none">
				{#each ageEntries as e}
					<circle
						cx={xAge(e.release_age ?? 0)}
						cy={yAgeRating(e.rating)}
						r="2"
						fill={(e.release_age ?? 0) >= 16 ? 'var(--ochre)' : 'var(--ink-muted)'}
						opacity="0.22"
					/>
				{/each}
			</g>

			<path
				d={ageCurvePath}
				fill="none"
				stroke="var(--paper)"
				stroke-width="5"
				opacity="0.9"
			/>
			<path
				d={ageCurvePath}
				fill="none"
				stroke="var(--ochre)"
				stroke-width="2.4"
				class="draw-line"
				style="--path-len: 1200"
			/>

			{#if activeAgePoint}
				<line
					x1={xAge(activeAgePoint.age)}
					x2={xAge(activeAgePoint.age)}
					y1={APAD.top}
					y2={AH - APAD.bottom}
					stroke="var(--ink)"
					opacity="0.3"
				/>
				<circle
					cx={xAge(activeAgePoint.age)}
					cy={yAgeRating(activeAgePoint.smoothed_rating)}
					r="5"
					fill="var(--paper)"
					stroke="var(--ochre)"
					stroke-width="2.2"
				/>
			{/if}

			<text x={xAge(50)} y={yAgeRating(8.4)} text-anchor="middle" class="callout-label">
				Survivorship curve
			</text>
		</svg>
	</div>

	<div class="sub-panel">
		<div class="sub-head">
			<span class="panel-kicker mono">Decades raided · watched year × origin decade</span>
			<span class="mono sub-readout">
				{#if hoveredCell}
					{hoveredCell.watched_year} ← {hoveredCell.decade === 1940 ? '≤1940s' : `${hoveredCell.decade}s`}: {hoveredCell.count} · avg {fmtRating(hoveredCell.mean, 2)}
				{:else}
					Size = count · Warmth = mean
				{/if}
			</span>
		</div>
		<svg
			viewBox="0 0 {MW} {MH}"
			class="sub-svg"
			role="img"
			aria-label="Matrix of watched year by release decade"
		>
			{#each decades as dec}
				<line
					x1={MPAD.left}
					x2={MW - MPAD.right}
					y1={myDecade(dec)}
					y2={myDecade(dec)}
					stroke="var(--rule)"
					stroke-dasharray="2 4"
				/>
				<text
					x={MPAD.left - 10}
					y={myDecade(dec) + 3.5}
					text-anchor="end"
					class="axis-label"
				>
					{dec === 1940 ? '≤40s' : `${dec}s`}
				</text>
			{/each}

			{#each years as yr, i}
				{#if i % 2 === 0 || yr === 2026}
					<text
						x={mxYear(yr)}
						y={MH - MPAD.bottom + 18}
						text-anchor="middle"
						class="axis-label"
					>
						{yr === 2016 || yr === 2026 ? yr : `'${String(yr).slice(2)}`}
					</text>
				{/if}
			{/each}

			{#each jpmdb.decade_matrix as cell}
				{const isHovered = $derived(hoveredCell?.watched_year === cell.watched_year &&
					hoveredCell?.decade === cell.decade)}
				<!-- svelte-ignore a11y_no_static_element_interactions -->
				<circle
					cx={mxYear(cell.watched_year)}
					cy={myDecade(cell.decade)}
					r={cellRadius(cell.count)}
					fill={ratingHeatColor(cell.mean)}
					opacity={isHovered ? 1 : 0.72}
					stroke={isHovered ? 'var(--ink)' : 'var(--paper)'}
					stroke-width={isHovered ? 1.8 : 0.8}
					style="cursor: pointer; transition: opacity 150ms ease"
					onpointerenter={() => (hoveredCell = cell)}
					onpointerleave={() => (hoveredCell = null)}
				/>
			{/each}
		</svg>
	</div>
</div>

<style>
	.nostalgia-readout {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		justify-content: space-between;
		gap: 0.5rem 1.5rem;
		padding-bottom: 0.75rem;
		margin-bottom: 1rem;
		border-bottom: 1px solid var(--rule);
	}

	.nr-year {
		font-size: 0.85rem;
		color: var(--ochre);
		font-weight: 600;
	}

	.nr-stats {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem 1.5rem;
		font-size: 0.76rem;
		color: var(--ink-muted);
	}

	.nr-stats span {
		display: inline-flex;
		align-items: center;
		gap: 0.38rem;
	}

	.nr-stats strong {
		color: var(--ink);
	}

	.inversion-wrap {
		margin-bottom: 2.25rem;
	}

	.wide-svg,
	.sub-svg {
		display: block;
		width: 100%;
		height: auto;
	}

	.sub-svg {
		cursor: crosshair;
	}

	.sub-grid {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 2.25rem;
		padding-top: 1.5rem;
		border-top: 1px solid var(--rule);
	}

	@media (max-width: 820px) {
		.sub-grid {
			grid-template-columns: 1fr;
			gap: 1.75rem;
		}
	}

	.sub-head {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		justify-content: space-between;
		gap: 0.35rem 1rem;
		margin-bottom: 0.5rem;
	}

	.panel-kicker {
		font-size: 0.7rem;
		letter-spacing: 0.1em;
		text-transform: uppercase;
		color: var(--ink-muted);
	}

	.sub-readout {
		font-size: 0.72rem;
		color: var(--ink);
	}
</style>
