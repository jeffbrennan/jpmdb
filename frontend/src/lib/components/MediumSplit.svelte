<script lang="ts">
	import { fmtRating, jpmdb } from '$lib/data';

	type MediumKey = 'Film' | 'TV' | 'Short' | 'Special';

	let hoveredYear = $state<number | null>(null);
	let hoveredMedium = $state<MediumKey | null>(null);
	let pinnedMedium = $state<MediumKey | null>(null);

	const activeMedium = $derived(hoveredMedium ?? pinnedMedium);

	const years = jpmdb.meta.years;
	const yearly = jpmdb.yearly;

	const W = 520;
	const H = 290;
	const PAD = { top: 26, right: 20, bottom: 34, left: 40 };
	const innerW = W - PAD.left - PAD.right;
	const innerH = H - PAD.top - PAD.bottom;

	function xPos(i: number): number {
		return PAD.left + (i / Math.max(1, years.length - 1)) * innerW;
	}

	function yPct(p: number): number {
		return PAD.top + (1 - p) * innerH;
	}

	function yRate(r: number): number {
		const minR = 5.5;
		const maxR = 9.0;
		const clamped = Math.max(minR, Math.min(maxR, r));
		return PAD.top + ((maxR - clamped) / (maxR - minR)) * innerH;
	}

	const FORMATS: { key: MediumKey; label: string; color: string }[] = [
		{ key: 'Film', label: 'Movies', color: 'var(--vermilion)' },
		{ key: 'TV', label: 'TV', color: 'var(--cobalt)' },
		{ key: 'Short', label: 'Shorts', color: 'var(--ochre)' },
		{ key: 'Special', label: 'Specials', color: 'var(--sage)' }
	];

	const stackedAreas = $derived.by(() => {
		const byYr = new Map<number, Record<MediumKey, number>>();
		for (const y of years) {
			byYr.set(y, { Film: 0, TV: 0, Short: 0, Special: 0 });
		}
		for (const pt of jpmdb.format_yearly) {
			const row = byYr.get(pt.year);
			if (row) row[pt.format] = pt.share;
		}

		const cumBottom = years.map(() => 0);
		return FORMATS.map((fmt) => {
			const topPts: [number, number][] = [];
			const botPts: [number, number][] = [];
			years.forEach((yr, i) => {
				const share = byYr.get(yr)?.[fmt.key] ?? 0;
				const y0 = cumBottom[i];
				const y1 = Math.min(1, y0 + share);
				cumBottom[i] = y1;
				botPts.push([xPos(i), yPct(y0)]);
				topPts.push([xPos(i), yPct(y1)]);
			});
			const d =
				topPts.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ') +
				' ' +
				botPts
					.reverse()
					.map(([x, y]) => `L${x.toFixed(1)},${y.toFixed(1)}`)
					.join(' ') +
				' Z';
			return { ...fmt, d };
		});
	});

	const tvLinePath = $derived(
		yearly
			.map(
				(y, i) =>
					`${i === 0 ? 'M' : 'L'}${xPos(i).toFixed(1)},${yRate(y.tv_mean ?? 7.5).toFixed(1)}`
			)
			.join(' ')
	);

	const filmLinePath = $derived(
		yearly
			.map(
				(y, i) =>
					`${i === 0 ? 'M' : 'L'}${xPos(i).toFixed(1)},${yRate(y.film_mean ?? 7.0).toFixed(1)}`
			)
			.join(' ')
	);

	const gapPolygon = $derived.by(() => {
		const top = yearly.map((y, i) => `${xPos(i).toFixed(1)},${yRate(y.tv_mean ?? 7.5).toFixed(1)}`);
		const bot = [...yearly]
			.reverse()
			.map(
				(y, revI) =>
					`${xPos(yearly.length - 1 - revI).toFixed(1)},${yRate(y.film_mean ?? 7.0).toFixed(1)}`
			);
		return `M${top.join(' L')} L${bot.join(' L')} Z`;
	});

	const activeYear = $derived(
		yearly.find((y) => y.year === (hoveredYear ?? jpmdb.meta.latest_year)) ??
			yearly[yearly.length - 1]
	);

	const tvDiff = $derived(
		activeYear.tv_mean !== null && activeYear.film_mean !== null
			? activeYear.tv_mean - activeYear.film_mean
			: null
	);

	function togglePin(key: MediumKey) {
		pinnedMedium = pinnedMedium === key ? null : key;
	}

	function onYearEnter(e: PointerEvent, yr: number) {
		if (e.pointerType !== 'mouse') return;
		hoveredYear = yr;
	}

	function onYearLeave(e: PointerEvent) {
		if (e.pointerType !== 'mouse') return;
		hoveredYear = null;
	}

	function onLegendEnter(e: PointerEvent, key: MediumKey) {
		if (e.pointerType !== 'mouse') return;
		hoveredMedium = key;
	}

	function onLegendLeave(e: PointerEvent) {
		if (e.pointerType !== 'mouse') return;
		hoveredMedium = null;
	}
</script>

<!-- Fixed-height structured readout: clean hierarchy, zero layout shift -->
<dl class="stat-strip mono">
	<div class="stat-cell">
		<dt>{activeYear.year}</dt>
		<dd
			class="stat-accent"
			style:color={tvDiff !== null && tvDiff < 0 ? 'var(--vermilion)' : 'var(--cobalt)'}
		>
			{#if tvDiff !== null}
				{tvDiff >= 0
					? `TV +${tvDiff.toFixed(2)}`
					: `Movies +${Math.abs(tvDiff).toFixed(2)}`}
			{:else}
				–
			{/if}
		</dd>
	</div>
	<div class="stat-cell">
		<dt>
			<span class="swatch" style:background="var(--vermilion)"></span>
			Movies
		</dt>
		<dd>
			<strong>{fmtRating(activeYear.film_mean, 2)}</strong>
			<span class="stat-sub">
				{Math.round((activeYear.film_count / activeYear.count) * 100)}%
			</span>
		</dd>
	</div>
	<div class="stat-cell">
		<dt>
			<span class="swatch" style:background="var(--cobalt)"></span>
			TV
		</dt>
		<dd>
			<strong>{fmtRating(activeYear.tv_mean, 2)}</strong>
			<span class="stat-sub">
				{Math.round((activeYear.tv_count / activeYear.count) * 100)}%
			</span>
		</dd>
	</div>
</dl>

<div class="split-grid">
	<!-- Left: Share of Watches -->
	<figure class="panel">
		<figcaption class="panel-cap">
			<span class="mono panel-kicker">What you watched</span>
		</figcaption>

		<svg
			viewBox="0 0 {W} {H}"
			class="panel-svg"
			role="img"
			aria-label="Share of movies, TV, shorts, and specials watched each year"
			onpointerleave={onYearLeave}
		>
			{#each [0, 0.25, 0.5, 0.75, 1] as p}
				<line
					x1={PAD.left}
					x2={W - PAD.right}
					y1={yPct(p)}
					y2={yPct(p)}
					stroke="var(--rule)"
					stroke-dasharray={p === 0 ? undefined : '2 4'}
				/>
				<text x={PAD.left - 8} y={yPct(p) + 3.5} text-anchor="end" class="axis-label">
					{Math.round(p * 100)}%
				</text>
			{/each}

			{#each stackedAreas as area}
				{const isDim = $derived(activeMedium !== null && activeMedium !== area.key)}
				{const isFocus = $derived(activeMedium === area.key)}
				<path
					d={area.d}
					fill={area.color}
					opacity={isFocus ? 0.95 : isDim ? 0.14 : area.key === 'Film' ? 0.78 : 0.85}
					stroke="var(--paper)"
					stroke-width="1"
				/>
			{/each}

			{#each years as yr, i}
				{const x = $derived(xPos(i))}
				{const colW = $derived(innerW / (years.length - 1))}
				<!-- svelte-ignore a11y_click_events_have_key_events -->
				<!-- svelte-ignore a11y_no_static_element_interactions -->
				<g
					onpointerenter={(e) => onYearEnter(e, yr)}
					onclick={() => (hoveredYear = hoveredYear === yr ? null : yr)}
				>
					<rect
						x={x - colW / 2}
						y={PAD.top}
						width={colW}
						height={innerH}
						fill="transparent"
					/>
					{#if yr === activeYear.year}
						<line
							x1={x}
							x2={x}
							y1={PAD.top}
							y2={H - PAD.bottom}
							stroke="var(--ink)"
							stroke-width="1.2"
							stroke-dasharray="3 3"
						/>
					{/if}
					{#if i % 2 === 0 || yr === 2026}
						<text
							x={x}
							y={H - PAD.bottom + 18}
							text-anchor="middle"
							class="axis-label"
							fill={yr === activeYear.year ? 'var(--vermilion)' : undefined}
						>
							{yr === 2016 || yr === 2026 ? yr : `'${String(yr).slice(2)}`}
						</text>
					{/if}
				</g>
			{/each}
		</svg>
	</figure>

	<!-- Right: Average Rating Gap (TV vs Movies) -->
	<figure class="panel">
		<figcaption class="panel-cap">
			<span class="mono panel-kicker">How you rated them</span>
		</figcaption>

		<svg
			viewBox="0 0 {W} {H}"
			class="panel-svg"
			role="img"
			aria-label="Average score for TV versus Movies from 2016 to 2026"
			onpointerleave={onYearLeave}
		>
			{#each [6, 7, 8, 9] as r}
				<line
					x1={PAD.left}
					x2={W - PAD.right}
					y1={yRate(r)}
					y2={yRate(r)}
					stroke="var(--rule)"
					stroke-dasharray="2 4"
				/>
				<text x={PAD.left - 8} y={yRate(r) + 3.5} text-anchor="end" class="axis-label">
					{r}.0
				</text>
			{/each}

			<path
				d={gapPolygon}
				fill="var(--cobalt-soft)"
				opacity={activeMedium && activeMedium !== 'TV' && activeMedium !== 'Film' ? 0.1 : 0.48}
			/>

			{#each yearly as y, i}
				{const x = $derived(xPos(i))}
				{const yF = $derived(yRate(y.film_mean ?? 7))}
				{const yT = $derived(yRate(y.tv_mean ?? 7.5))}
				{const isActive = $derived(y.year === activeYear.year)}
				<line
					x1={x}
					x2={x}
					y1={yT}
					y2={yF}
					stroke={isActive ? 'var(--ink)' : 'var(--rule-strong)'}
					stroke-width={isActive ? 1.8 : 1}
					opacity={activeMedium && activeMedium !== 'TV' && activeMedium !== 'Film' ? 0.18 : 1}
				/>
			{/each}

			<path
				d={tvLinePath}
				fill="none"
				stroke="var(--cobalt)"
				stroke-width={activeMedium === 'TV' ? 3.2 : 2.3}
				opacity={activeMedium && activeMedium !== 'TV' ? 0.18 : 1}
				class="draw-line"
				style="--path-len: 900"
			/>
			<path
				d={filmLinePath}
				fill="none"
				stroke="var(--vermilion)"
				stroke-width={activeMedium === 'Film' ? 3.2 : 2.3}
				opacity={activeMedium && activeMedium !== 'Film' ? 0.18 : 1}
				class="draw-line"
				style="--path-len: 900"
			/>

			{#each yearly as y, i}
				{const x = $derived(xPos(i))}
				{const yF = $derived(yRate(y.film_mean ?? 7))}
				{const yT = $derived(yRate(y.tv_mean ?? 7.5))}
				{const isActive = $derived(y.year === activeYear.year)}
				{const colW = $derived(innerW / (years.length - 1))}
				<!-- svelte-ignore a11y_click_events_have_key_events -->
				<!-- svelte-ignore a11y_no_static_element_interactions -->
				<g
					onpointerenter={(e) => onYearEnter(e, y.year)}
					onclick={() => (hoveredYear = hoveredYear === y.year ? null : y.year)}
				>
					<rect
						x={x - colW / 2}
						y={PAD.top}
						width={colW}
						height={innerH}
						fill="transparent"
					/>
					<circle
						cx={x}
						cy={yT}
						r={isActive ? 5.2 : 3.6}
						fill="var(--cobalt)"
						stroke="var(--paper)"
						stroke-width="1.5"
						opacity={activeMedium && activeMedium !== 'TV' ? 0.18 : 1}
					/>
					<circle
						cx={x}
						cy={yF}
						r={isActive ? 5.2 : 3.6}
						fill="var(--vermilion)"
						stroke="var(--paper)"
						stroke-width="1.5"
						opacity={activeMedium && activeMedium !== 'Film' ? 0.18 : 1}
					/>
					{#if i % 2 === 0 || y.year === 2026}
						<text
							x={x}
							y={H - PAD.bottom + 18}
							text-anchor="middle"
							class="axis-label"
							fill={isActive ? 'var(--vermilion)' : undefined}
						>
							{y.year === 2016 || y.year === 2026 ? y.year : `'${String(y.year).slice(2)}`}
						</text>
					{/if}
				</g>
			{/each}

			<text
				x={xPos(years.length - 1) - 4}
				y={yRate(yearly[yearly.length - 1].tv_mean ?? 7.6) - 10}
				text-anchor="end"
				class="callout-meta"
				fill="var(--cobalt)"
				opacity={activeMedium && activeMedium !== 'TV' ? 0.2 : 1}
			>
				TV {fmtRating(yearly[yearly.length - 1].tv_mean, 2)}
			</text>
			<text
				x={xPos(years.length - 1) - 4}
				y={yRate(yearly[yearly.length - 1].film_mean ?? 6.6) + 17}
				text-anchor="end"
				class="callout-meta"
				fill="var(--vermilion)"
				opacity={activeMedium && activeMedium !== 'Film' ? 0.2 : 1}
			>
				Movies {fmtRating(yearly[yearly.length - 1].film_mean, 2)}
			</text>
		</svg>
	</figure>
</div>

<!-- Shared interactive hover-to-highlight legend -->
<div class="legend-bar">
	<div class="legend" role="group" aria-label="Highlight type">
		{#each FORMATS as fmt}
			<button
				type="button"
				class={[
					'legend-btn',
					activeMedium === fmt.key && 'is-active',
					activeMedium !== null && activeMedium !== fmt.key && 'is-dim'
				]}
				aria-pressed={pinnedMedium === fmt.key}
				onpointerenter={(e) => onLegendEnter(e, fmt.key)}
				onpointerleave={onLegendLeave}
				onclick={() => togglePin(fmt.key)}
			>
				<span class="swatch" style:background={fmt.color}></span>
				<span>{fmt.label}</span>
			</button>
		{/each}
	</div>
</div>

<style>
	.stat-strip {
		display: grid;
		grid-template-columns: repeat(3, minmax(0, 1fr));
		gap: 0.75rem 1.25rem;
		margin: 0 0 1.25rem;
		padding-bottom: 0.85rem;
		border-bottom: 1px solid var(--rule);
	}

	@media (max-width: 640px) {
		.stat-strip {
			gap: 0.5rem 0.65rem;
		}
	}

	.stat-cell {
		display: flex;
		flex-direction: column;
		gap: 0.2rem;
		min-width: 0;
	}

	.stat-cell dt {
		display: flex;
		align-items: center;
		gap: 0.35rem;
		font-size: 0.68rem;
		letter-spacing: 0.08em;
		text-transform: uppercase;
		color: var(--ink-muted);
		white-space: nowrap;
	}

	.stat-cell dd {
		margin: 0;
		display: flex;
		align-items: baseline;
		gap: 0.4rem;
		font-size: 0.88rem;
		color: var(--ink);
		white-space: nowrap;
	}

	.stat-cell dd strong {
		font-weight: 500;
	}

	.stat-sub {
		font-size: 0.74rem;
		color: var(--ink-muted);
	}

	.stat-accent {
		font-weight: 500;
	}

	.split-grid {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 2.25rem;
	}

	@media (max-width: 820px) {
		.split-grid {
			grid-template-columns: 1fr;
			gap: 2rem;
		}
	}

	.panel {
		margin: 0;
	}

	.panel-cap {
		margin-bottom: 0.55rem;
	}

	.panel-kicker {
		font-size: 0.72rem;
		letter-spacing: 0.1em;
		text-transform: uppercase;
		color: var(--ink);
	}

	.panel-svg {
		width: 100%;
		height: auto;
		display: block;
	}

	.legend-bar {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.65rem 1.5rem;
		margin-top: 0.85rem;
		padding-top: 0.75rem;
		border-top: 1px solid var(--rule);
	}
</style>
