<script lang="ts">
	import { onMount } from 'svelte';
	import {
		diffColor,
		fmtRating,
		fmtSigned,
		fmtVotes,
		formatColor,
		imdbUrl,
		jpmdb
	} from '$lib/data';

	type SortField = 'idx' | 'rating' | 'imdb' | 'imdb_diff' | 'start_year';

	const CHUNK_SIZE = 100;

	let query = $state('');
	let yearFilter = $state<number | 'all'>(jpmdb.meta.latest_year);
	let formatFilter = $state<string>('all');
	let eraFilter = $state<string>('all');
	let sortField = $state<SortField>('idx');
	let sortDir = $state<'desc' | 'asc'>('desc');

	let scrollerEl = $state<HTMLDivElement | null>(null);
	let listW = $state(900);
	let renderLimit = $state(CHUNK_SIZE);
	let tableInView = $state(false);

	function updateTableVisibility() {
		if (!scrollerEl) return;
		const rect = scrollerEl.getBoundingClientRect();
		const vh = window.visualViewport?.height ?? window.innerHeight;
		tableInView = rect.top >= -1 && rect.bottom <= vh + 1;
	}

	onMount(() => {
		updateTableVisibility();
		window.addEventListener('scroll', updateTableVisibility, { passive: true });
		window.addEventListener('resize', updateTableVisibility);
		window.visualViewport?.addEventListener('resize', updateTableVisibility);
		return () => {
			window.removeEventListener('scroll', updateTableVisibility);
			window.removeEventListener('resize', updateTableVisibility);
			window.visualViewport?.removeEventListener('resize', updateTableVisibility);
		};
	});

	const isMobile = $derived(listW > 0 && listW < 680);

	const filtered = $derived.by(() => {
		const q = query.trim().toLowerCase();
		const list = jpmdb.entries.filter((e) => {
			if (yearFilter !== 'all' && e.watched_year !== yearFilter) return false;
			if (formatFilter !== 'all') {
				if (formatFilter === 'TV') {
					if (e.format !== 'TV' && e.format !== 'Miniseries') return false;
				} else if (e.format !== formatFilter) {
					return false;
				}
			}
			if (eraFilter !== 'all' && e.age_bucket !== eraFilter) return false;
			if (q) {
				const hay = `${e.title} ${e.genres.join(' ')} ${e.start_year ?? ''}`.toLowerCase();
				if (!hay.includes(q)) return false;
			}
			return true;
		});

		const dir = sortDir === 'desc' ? -1 : 1;
		return [...list].sort((a, b) => {
			const av = a[sortField] ?? -999;
			const bv = b[sortField] ?? -999;
			return (av - bv) * dir;
		});
	});

	const visibleRows = $derived(filtered.slice(0, renderLimit));

	function resetList() {
		renderLimit = CHUNK_SIZE;
		if (scrollerEl) scrollerEl.scrollTop = 0;
	}

	function toggleSort(field: SortField) {
		if (sortField === field) {
			sortDir = sortDir === 'desc' ? 'asc' : 'desc';
		} else {
			sortField = field;
			sortDir = 'desc';
		}
		resetList();
	}

	function onScroll(e: Event) {
		const el = e.currentTarget as HTMLDivElement;
		if (
			renderLimit < filtered.length &&
			el.scrollTop + el.clientHeight >= el.scrollHeight - 480
		) {
			renderLimit = Math.min(filtered.length, renderLimit + CHUNK_SIZE);
		}
	}
</script>

<div class="ledger" bind:clientWidth={listW}>
	<div class="ledger-controls">
		<input
			type="search"
			class="ledger-search mono"
			placeholder="Search title, genre, or year…"
			bind:value={query}
			oninput={resetList}
		/>

		<div class="ledger-selects">
			<select
				aria-label="Filter by watched year"
				class="ledger-select mono"
				value={String(yearFilter)}
				onchange={(e) => {
					const v = e.currentTarget.value;
					yearFilter = v === 'all' ? 'all' : Number(v);
					resetList();
				}}
			>
				<option value="all">All years</option>
				{#each [...jpmdb.meta.years].reverse() as yr}
					<option value={String(yr)}>{yr}</option>
				{/each}
			</select>

			<select
				aria-label="Filter by type"
				class="ledger-select mono"
				bind:value={formatFilter}
				onchange={resetList}
			>
				<option value="all">All types</option>
				<option value="Film">Movies</option>
				<option value="TV">TV</option>
				<option value="Short">Shorts</option>
				<option value="Special">Specials</option>
			</select>

			<select
				aria-label="Filter by release era"
				class="ledger-select mono"
				bind:value={eraFilter}
				onchange={resetList}
			>
				<option value="all">All eras</option>
				<option value="New Release">New (≤1 yr)</option>
				<option value="Recent">Recent (2–5 yrs)</option>
				<option value="Catalog">Older (6–15 yrs)</option>
				<option value="Nostalgia">Throwback (16+ yrs)</option>
			</select>
		</div>
	</div>

	<div class="ledger-status mono">
		<span>{filtered.length.toLocaleString()} watches</span>
		{#if isMobile}
			<div class="mobile-sort" role="group" aria-label="Sort by">
				<button
					type="button"
					class={['ms-btn', sortField === 'idx' && 'is-on']}
					onclick={() => toggleSort('idx')}
				>
					Order {sortField === 'idx' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
				</button>
				<button
					type="button"
					class={['ms-btn', sortField === 'rating' && 'is-on']}
					onclick={() => toggleSort('rating')}
				>
					Score {sortField === 'rating' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
				</button>
				<button
					type="button"
					class={['ms-btn', sortField === 'imdb_diff' && 'is-on']}
					onclick={() => toggleSort('imdb_diff')}
				>
					Diff {sortField === 'imdb_diff' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
				</button>
			</div>
		{/if}
	</div>

	<!-- Desktop sticky column header -->
	{#if !isMobile}
		<div class="vtable-head mono">
			<div class="vc-id">
				<button type="button" onclick={() => toggleSort('idx')}>
					Order {sortField === 'idx' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
				</button>
			</div>
			<div class="vc-title">Title</div>
			<div class="vc-type">Type</div>
			<div class="vc-num">
				<button type="button" onclick={() => toggleSort('start_year')}>
					Year {sortField === 'start_year' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
				</button>
			</div>
			<div class="vc-bar">
				<button type="button" onclick={() => toggleSort('rating')}>
					You {sortField === 'rating' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
				</button>
			</div>
			<div class="vc-num">
				<button type="button" onclick={() => toggleSort('imdb')}>
					IMDb {sortField === 'imdb' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
				</button>
			</div>
			<div class="vc-num">
				<button type="button" onclick={() => toggleSort('imdb_diff')}>
					Diff {sortField === 'imdb_diff' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
				</button>
			</div>
			<div class="vc-votes">Votes</div>
		</div>
	{/if}

	<!-- Continuous scroll viewport with natural scroll chaining and multi-line title reflow -->
	<div
		class={['vlist-viewport', tableInView && 'is-scrollable']}
		bind:this={scrollerEl}
		onscroll={onScroll}
	>
		{#each visibleRows as row (row.id)}
			{#if isMobile}
				<a
					class="m-row"
					href={imdbUrl(row.tconst)}
					target="_blank"
					rel="noreferrer"
				>
					<div class="m-main">
						<span class="serif m-title">{row.title}</span>
						<span class="mono m-sub">
							<span class="swatch" style:background={formatColor(row.format)}></span>
							<span>{row.format === 'Film' ? 'Movie' : row.format}</span>
							{#if row.start_year}
								<span>· {row.start_year}</span>
							{/if}
							{#if row.genres.length > 0}
								<span>· {row.genres[0]}</span>
							{/if}
						</span>
					</div>
					<div class="m-scores mono">
						<strong
							class="m-rating"
							style:color={row.rating >= 8
								? 'var(--vermilion)'
								: row.rating <= 4.5
									? 'var(--cobalt)'
									: 'var(--ink)'}
						>
							{fmtRating(row.rating)}
						</strong>
						{#if row.imdb !== null}
							<span class="m-imdb">
								IMDb {fmtRating(row.imdb)}
								<span style:color={diffColor(row.imdb_diff)}>
									{fmtSigned(row.imdb_diff)}
								</span>
							</span>
						{/if}
					</div>
				</a>
			{:else}
				<div class="vtable-row">
					<div class="vc-id mono muted">{row.id}</div>
					<div class="vc-title">
						<a
							class="serif row-title"
							href={imdbUrl(row.tconst)}
							target="_blank"
							rel="noreferrer"
						>
							{row.title}
						</a>
						{#if row.genres.length > 0}
							<span class="mono row-genres">{row.genres.slice(0, 2).join(' · ')}</span>
						{/if}
					</div>
					<div class="vc-type mono">
						<span class="swatch" style:background={formatColor(row.format)}></span>
						{row.format === 'Film' ? 'Movie' : row.format}
					</div>
					<div class="vc-num mono muted">{row.start_year ?? '–'}</div>
					<div class="vc-bar mono">
						<div class="inline-score">
							<div class="inline-track">
								<div
									class="inline-fill"
									style:width="{row.rating * 10}%"
									style:background={row.rating >= 8
										? 'var(--vermilion)'
										: row.rating <= 4.5
											? 'var(--cobalt)'
											: 'var(--ink)'}
								></div>
							</div>
							<strong class="score-val">{fmtRating(row.rating)}</strong>
						</div>
					</div>
					<div
						class="vc-num mono muted"
						title={row.imdb_is_season && row.season
							? `Season ${row.season} IMDb average`
							: 'IMDb rating'}
					>
						{fmtRating(row.imdb)}
					</div>
					<div class="vc-num mono" style:color={diffColor(row.imdb_diff)}>
						{fmtSigned(row.imdb_diff)}
					</div>
					<div class="vc-votes mono muted">{fmtVotes(row.votes)}</div>
				</div>
			{/if}
		{/each}
	</div>
</div>

<style>
	.ledger-controls {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: 0.75rem 1.25rem;
		padding-bottom: 0.9rem;
		border-bottom: 1px solid var(--rule);
	}

	.ledger-search {
		flex: 1 1 220px;
		font-size: 0.82rem;
		color: var(--ink);
		background: transparent;
		border: none;
		border-bottom: 1px solid var(--rule-strong);
		padding: 0.45rem 0;
		outline: none;
		transition: border-color 150ms ease;
	}

	.ledger-search:focus {
		border-bottom-color: var(--vermilion);
	}

	.ledger-search::placeholder {
		color: var(--ink-faint);
	}

	.ledger-selects {
		display: flex;
		flex-wrap: wrap;
		gap: 0.5rem 0.75rem;
	}

	.ledger-select {
		font-size: 0.75rem;
		color: var(--ink);
		background: var(--paper-deep);
		border: 1px solid var(--rule);
		border-radius: 3px;
		padding: 0.38rem 0.55rem;
		cursor: pointer;
	}

	.ledger-status {
		display: flex;
		flex-wrap: wrap;
		justify-content: space-between;
		align-items: center;
		gap: 0.5rem 1rem;
		padding-block: 0.7rem;
		font-size: 0.74rem;
		color: var(--ink-muted);
	}

	.mobile-sort {
		display: flex;
		align-items: center;
		gap: 0.85rem;
	}

	.ms-btn {
		font-size: 0.72rem;
		color: var(--ink-muted);
		padding: 0.15rem 0;
		border-bottom: 1.5px solid transparent;
	}

	.ms-btn.is-on {
		color: var(--ink);
		border-bottom-color: var(--vermilion);
	}

	/* Desktop grid */
	.vtable-head,
	.vtable-row {
		display: grid;
		grid-template-columns: 5.5rem minmax(0, 1fr) 6.5rem 3.5rem 8.25rem 3.5rem 3.5rem 4.2rem;
		align-items: center;
		gap: 0.6rem;
		padding-inline: 0.4rem;
	}

	.vtable-head {
		font-size: 0.7rem;
		letter-spacing: 0.08em;
		text-transform: uppercase;
		color: var(--ink-muted);
		padding-block: 0.6rem;
		border-bottom: 1px solid var(--rule-strong);
	}

	@media (hover: hover) {
		.vtable-head button:hover {
			color: var(--vermilion);
		}
	}

	.vlist-viewport {
		height: min(620px, 70vh);
		overflow-y: hidden;
		overscroll-behavior: auto;
		-webkit-overflow-scrolling: touch;
		border-bottom: 1px solid var(--rule);
	}

	.vlist-viewport.is-scrollable {
		overflow-y: auto;
	}

	.vtable-row {
		padding-block: 0.62rem;
		border-bottom: 1px solid var(--rule);
		content-visibility: auto;
		contain-intrinsic-size: auto 46px;
	}

	@media (hover: hover) {
		.vtable-row:hover {
			background: var(--paper-wash);
		}
	}

	.vc-id {
		font-size: 0.72rem;
	}

	.vc-title {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		gap: 0.15rem 0.6rem;
		min-width: 0;
	}

	.row-title {
		font-size: 0.98rem;
		line-height: 1.28;
	}

	.row-genres {
		font-size: 0.69rem;
		color: var(--ink-faint);
		white-space: nowrap;
	}

	.vc-type {
		display: flex;
		align-items: center;
		gap: 0.35rem;
		font-size: 0.73rem;
		color: var(--ink-muted);
		white-space: nowrap;
	}

	.vc-num,
	.vc-votes {
		font-size: 0.76rem;
		text-align: right;
		white-space: nowrap;
	}

	.vc-bar {
		font-size: 0.78rem;
	}

	.inline-score {
		display: flex;
		align-items: center;
		gap: 0.5rem;
	}

	.inline-track {
		flex: 1;
		height: 3px;
		background: var(--rule);
		border-radius: 1.5px;
		overflow: hidden;
	}

	.inline-fill {
		height: 100%;
		border-radius: 1.5px;
	}

	.score-val {
		min-width: 2rem;
		text-align: right;
		font-weight: 500;
	}

	.muted {
		color: var(--ink-muted);
	}

	/* Mobile rows: natural title reflow, zero horizontal scroll */
	.m-row {
		display: flex;
		align-items: flex-start;
		justify-content: space-between;
		gap: 0.85rem;
		padding: 0.7rem 0.15rem;
		border-bottom: 1px solid var(--rule);
		text-decoration: none;
		content-visibility: auto;
		contain-intrinsic-size: auto 66px;
	}

	.m-main {
		display: flex;
		flex-direction: column;
		gap: 0.24rem;
		min-width: 0;
		flex: 1;
	}

	.m-title {
		font-size: 1rem;
		line-height: 1.26;
		color: var(--ink);
	}

	.m-sub {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.2rem 0.32rem;
		font-size: 0.69rem;
		color: var(--ink-muted);
	}

	.m-scores {
		display: flex;
		flex-direction: column;
		align-items: flex-end;
		gap: 0.12rem;
		flex-shrink: 0;
		padding-top: 0.05rem;
	}

	.m-rating {
		font-size: 0.96rem;
		font-weight: 600;
		line-height: 1.1;
	}

	.m-imdb {
		font-size: 0.66rem;
		color: var(--ink-muted);
		display: flex;
		gap: 0.3rem;
		white-space: nowrap;
	}
</style>
