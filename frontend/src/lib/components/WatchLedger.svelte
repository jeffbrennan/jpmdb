<script lang="ts">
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

	let query = $state('');
	let yearFilter = $state<number | 'all'>(2026);
	let formatFilter = $state<string>('all');
	let eraFilter = $state<string>('all');
	let sortField = $state<SortField>('idx');
	let sortDir = $state<'desc' | 'asc'>('desc');
	let page = $state(0);

	const PAGE_SIZE = 40;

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

	const totalPages = $derived(Math.max(1, Math.ceil(filtered.length / PAGE_SIZE)));
	const safePage = $derived(Math.min(page, totalPages - 1));
	const visibleRows = $derived(
		filtered.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE)
	);

	function toggleSort(field: SortField) {
		if (sortField === field) {
			sortDir = sortDir === 'desc' ? 'asc' : 'desc';
		} else {
			sortField = field;
			sortDir = 'desc';
		}
		page = 0;
	}

	function setYear(yr: number | 'all') {
		yearFilter = yr;
		page = 0;
	}
</script>

<div class="ledger">
	<div class="ledger-controls">
		<input
			type="search"
			class="ledger-search mono"
			placeholder="Search title, genre, or year…"
			bind:value={query}
			oninput={() => (page = 0)}
		/>

		<div class="ledger-selects">
			<select
				aria-label="Filter by watched year"
				class="ledger-select mono"
				value={String(yearFilter)}
				onchange={(e) => {
					const v = e.currentTarget.value;
					setYear(v === 'all' ? 'all' : Number(v));
				}}
			>
				<option value="all">All years (2016–2026)</option>
				{#each [...jpmdb.meta.years].reverse() as yr}
					<option value={String(yr)}>{yr}</option>
				{/each}
			</select>

			<select
				aria-label="Filter by type"
				class="ledger-select mono"
				bind:value={formatFilter}
				onchange={() => (page = 0)}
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
				onchange={() => (page = 0)}
			>
				<option value="all">All eras</option>
				<option value="New Release">New release (≤1 yr)</option>
				<option value="Recent">Recent (2–5 yrs)</option>
				<option value="Catalog">Older (6–15 yrs)</option>
				<option value="Nostalgia">Throwback (16+ yrs)</option>
			</select>
		</div>
	</div>

	<div class="ledger-status mono">
		<span>{filtered.length.toLocaleString()} watches</span>
		{#if totalPages > 1}
			<div class="pager">
				<button
					class="pager-btn"
					disabled={safePage === 0}
					onclick={() => (page = Math.max(0, safePage - 1))}
				>
					← Prev
				</button>
				<span>{safePage + 1} / {totalPages}</span>
				<button
					class="pager-btn"
					disabled={safePage >= totalPages - 1}
					onclick={() => (page = Math.min(totalPages - 1, safePage + 1))}
				>
					Next →
				</button>
			</div>
		{/if}
	</div>

	<div class="table-scroll">
		<table class="ledger-table">
			<thead>
				<tr class="mono">
					<th class="col-id">
						<button onclick={() => toggleSort('idx')}>
							Order {sortField === 'idx' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
						</button>
					</th>
					<th class="col-title">Title</th>
					<th class="col-meta">Type</th>
					<th class="col-num">
						<button onclick={() => toggleSort('start_year')}>
							Year {sortField === 'start_year' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
						</button>
					</th>
					<th class="col-bar">
						<button onclick={() => toggleSort('rating')}>
							You {sortField === 'rating' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
						</button>
					</th>
					<th class="col-num">
						<button onclick={() => toggleSort('imdb')}>
							IMDb {sortField === 'imdb' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
						</button>
					</th>
					<th class="col-num">
						<button onclick={() => toggleSort('imdb_diff')}>
							Diff {sortField === 'imdb_diff' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
						</button>
					</th>
					<th class="col-num hide-sm">Votes</th>
				</tr>
			</thead>
			<tbody>
				{#each visibleRows as row (row.id)}
					<tr>
						<td class="mono col-id muted">{row.id}</td>
						<td class="col-title">
							<a
								class="serif row-title"
								href={imdbUrl(row.tconst)}
								target="_blank"
								rel="noreferrer"
							>
								{row.title}
							</a>
							{#if row.genres.length > 0}
								<span class="mono row-genres hide-sm">{row.genres.slice(0, 2).join(' · ')}</span>
							{/if}
						</td>
						<td class="mono col-meta">
							<span class="swatch" style:background={formatColor(row.format)}></span>
							{row.format === 'Film' ? 'Movie' : row.format}
						</td>
						<td class="mono col-num muted">{row.start_year ?? '—'}</td>
						<td class="mono col-bar">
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
						</td>
						<td
							class="mono col-num muted"
							title={row.imdb_is_season && row.season
								? `Season ${row.season} IMDb average`
								: 'IMDb rating'}
						>
							{fmtRating(row.imdb)}
						</td>
						<td class="mono col-num" style:color={diffColor(row.imdb_diff)}>
							{fmtSigned(row.imdb_diff)}
						</td>
						<td class="mono col-num muted hide-sm">{fmtVotes(row.votes)}</td>
					</tr>
				{/each}
			</tbody>
		</table>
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
		flex: 1 1 240px;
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
		gap: 0.65rem 1rem;
	}

	.ledger-select {
		font-size: 0.76rem;
		color: var(--ink);
		background: var(--paper-deep);
		border: 1px solid var(--rule);
		border-radius: 3px;
		padding: 0.4rem 0.6rem;
		cursor: pointer;
	}

	.ledger-status {
		display: flex;
		justify-content: space-between;
		align-items: center;
		padding-block: 0.75rem;
		font-size: 0.74rem;
		color: var(--ink-muted);
	}

	.pager {
		display: flex;
		align-items: center;
		gap: 0.85rem;
	}

	.pager-btn {
		color: var(--ink);
		padding: 0.15rem 0.35rem;
		border-bottom: 1px solid transparent;
	}

	.pager-btn:hover:not(:disabled) {
		color: var(--vermilion);
		border-bottom-color: var(--vermilion);
	}

	.pager-btn:disabled {
		color: var(--ink-faint);
		cursor: default;
	}

	.table-scroll {
		width: 100%;
		overflow-x: auto;
	}

	.ledger-table {
		width: 100%;
		border-collapse: collapse;
		text-align: left;
	}

	.ledger-table th {
		font-size: 0.7rem;
		font-weight: 400;
		letter-spacing: 0.08em;
		text-transform: uppercase;
		color: var(--ink-muted);
		padding: 0.65rem 0.5rem;
		border-bottom: 1px solid var(--rule-strong);
		white-space: nowrap;
	}

	.ledger-table th button:hover {
		color: var(--vermilion);
	}

	.ledger-table td {
		padding: 0.62rem 0.5rem;
		border-bottom: 1px solid var(--rule);
		vertical-align: middle;
	}

	.ledger-table tbody tr:hover {
		background: var(--paper-wash);
	}

	.col-id {
		width: 5.5rem;
		font-size: 0.74rem;
	}

	.col-title {
		min-width: 14rem;
	}

	.row-title {
		font-size: 1rem;
		margin-right: 0.65rem;
	}

	.row-genres {
		font-size: 0.7rem;
		color: var(--ink-faint);
	}

	.col-meta {
		font-size: 0.74rem;
		white-space: nowrap;
		color: var(--ink-muted);
	}

	.col-meta .swatch {
		margin-right: 0.35rem;
		vertical-align: middle;
	}

	.col-num {
		font-size: 0.78rem;
		text-align: right;
		white-space: nowrap;
	}

	.col-bar {
		width: 8.5rem;
		font-size: 0.8rem;
	}

	.inline-score {
		display: flex;
		align-items: center;
		gap: 0.55rem;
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

	@media (max-width: 720px) {
		.hide-sm {
			display: none;
		}
	}
</style>
