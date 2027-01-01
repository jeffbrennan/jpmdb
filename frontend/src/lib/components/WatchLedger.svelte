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
				aria-label="Filter by medium"
				class="ledger-select mono"
				bind:value={formatFilter}
				onchange={() => (page = 0)}
			>
				<option value="all">All media</option>
				<option value="Film">Film</option>
				<option value="TV">TV & Miniseries</option>
				<option value="Short">Short</option>
				<option value="Special">Special</option>
			</select>

			<select
				aria-label="Filter by release era"
				class="ledger-select mono"
				bind:value={eraFilter}
				onchange={() => (page = 0)}
			>
				<option value="all">All eras</option>
				<option value="New Release">New Release (≤1 yr)</option>
				<option value="Recent">Recent (2–5 yrs)</option>
				<option value="Catalog">Catalog (6–15 yrs)</option>
				<option value="Nostalgia">Nostalgia (16+ yrs)</option>
			</select>
		</div>
	</div>

	<div class="ledger-status mono">
		<span>{filtered.length.toLocaleString()} entries</span>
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
					<th class="col-meta">Medium</th>
					<th class="col-num">
						<button onclick={() => toggleSort('start_year')}>
							Rel. {sortField === 'start_year' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
						</button>
					</th>
					<th class="col-bar">
						<button onclick={() => toggleSort('rating')}>
							Juan {sortField === 'rating' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
						</button>
					</th>
					<th class="col-num">
						<button onclick={() => toggleSort('imdb')}>
							IMDb {sortField === 'imdb' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
						</button>
					</th>
					<th class="col-num">
						<button onclick={() => toggleSort('imdb_diff')}>
							Δ {sortField === 'imdb_diff' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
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
							{row.format}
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
						<td class="mono col-num muted">{fmtRating(row.imdb)}</td>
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
		padding: 0.4rem 0;
		outline: none;
	}

	.ledger-search:focus {
		border-bottom-color: var(--vermilion);
	}

	.ledger-selects {
		display: flex;
		flex-wrap: wrap;
		gap: 0.65rem 1.1rem;
	}

	.ledger-select {
		font-size: 0.76rem;
		color: var(--ink-muted);
		background: transparent;
		border: none;
		border-bottom: 1px solid var(--rule);
		padding: 0.35rem 0.2rem;
		cursor: pointer;
	}

	.ledger-select:focus {
		outline: none;
		color: var(--ink);
		border-bottom-color: var(--vermilion);
	}

	.ledger-status {
		display: flex;
		align-items: center;
		justify-content: space-between;
		padding: 0.65rem 0;
		font-size: 0.72rem;
		color: var(--ink-muted);
	}

	.pager {
		display: inline-flex;
		align-items: center;
		gap: 0.85rem;
	}

	.pager-btn {
		font-family: var(--font-mono);
		font-size: 0.72rem;
		color: var(--ink);
		transition: color 150ms ease;
	}

	.pager-btn:hover:not(:disabled) {
		color: var(--vermilion);
	}

	.pager-btn:disabled {
		opacity: 0.32;
		cursor: default;
	}

	.table-scroll {
		width: 100%;
		overflow-x: auto;
	}

	.ledger-table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.86rem;
	}

	.ledger-table th {
		text-align: left;
		font-size: 0.68rem;
		letter-spacing: 0.08em;
		text-transform: uppercase;
		color: var(--ink-muted);
		padding: 0.55rem 0.5rem;
		border-top: 1px solid var(--rule-strong);
		border-bottom: 1px solid var(--rule-strong);
		white-space: nowrap;
	}

	.ledger-table td {
		padding: 0.58rem 0.5rem;
		border-bottom: 1px solid var(--rule);
		vertical-align: baseline;
	}

	.ledger-table tbody tr:hover {
		background: var(--paper-wash);
	}

	.col-id {
		width: 84px;
		font-size: 0.72rem;
		white-space: nowrap;
	}

	.col-title {
		min-width: 210px;
	}

	.row-title {
		font-size: 0.98rem;
		margin-right: 0.55rem;
	}

	.row-genres {
		font-size: 0.68rem;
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
		text-align: right !important;
		font-size: 0.76rem;
		white-space: nowrap;
	}

	.col-bar {
		width: 132px;
		white-space: nowrap;
	}

	.inline-score {
		display: inline-flex;
		align-items: center;
		gap: 0.5rem;
		width: 100%;
	}

	.inline-track {
		flex: 1;
		height: 3.5px;
		background: var(--rule);
		border-radius: 2px;
		overflow: hidden;
	}

	.inline-fill {
		height: 100%;
		border-radius: 2px;
	}

	.score-val {
		font-size: 0.78rem;
		min-width: 3ch;
		text-align: right;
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
