<script lang="ts">
	import { onMount } from 'svelte';
	import {
		diffColor,
		fmtRating,
		fmtSigned,
		fmtVotes,
		jpmdb,
		loadCredits
	} from '$lib/data';
	import Dropdown from '$lib/components/Dropdown.svelte';
	import { detail } from '$lib/detail.svelte';
	import { genreIcon, rankGenres } from '$lib/genres';
	import type { TitleCredits } from '$lib/types';

	type SortField = 'idx' | 'rating' | 'imdb' | 'imdb_diff' | 'start_year';

	const CHUNK_SIZE = 100;

	const YEARS = [
		{ value: 'all', label: 'All years' },
		...[...jpmdb.meta.years].reverse().map((y) => ({ value: String(y), label: String(y) }))
	];
	const TYPES = [
		{ value: 'all', label: 'All types' },
		{ value: 'Film', label: 'Movies' },
		{ value: 'TV', label: 'TV' },
		{ value: 'Short', label: 'Shorts' },
		{ value: 'Special', label: 'Specials' }
	];
	const ERAS = [
		{ value: 'all', label: 'All eras' },
		{ value: 'New Release', label: 'New', note: '1 year or less' },
		{ value: 'Recent', label: 'Recent', note: '2–5 years' },
		{ value: 'Catalog', label: 'Older', note: '6–15 years' },
		{ value: 'Nostalgia', label: 'Classic', note: '16+ years' }
	];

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
	let credits = $state.raw<Record<string, TitleCredits>>({});

	function updateTableVisibility() {
		if (!scrollerEl) return;
		const rect = scrollerEl.getBoundingClientRect();
		const vh = window.visualViewport?.height ?? window.innerHeight;
		tableInView = rect.top >= -1 && rect.bottom <= vh + 1;
	}

	onMount(() => {
		// Cast and directors, for search here and for the first title opened anywhere.
		// Waits for the page to settle; titles stay searchable without it.
		const timer = setTimeout(() => loadCredits().then((c) => (credits = c), () => {}), 1500);
		updateTableVisibility();
		window.addEventListener('scroll', updateTableVisibility, { passive: true });
		window.addEventListener('resize', updateTableVisibility);
		window.visualViewport?.addEventListener('resize', updateTableVisibility);
		return () => {
			clearTimeout(timer);
			window.removeEventListener('scroll', updateTableVisibility);
			window.removeEventListener('resize', updateTableVisibility);
			window.visualViewport?.removeEventListener('resize', updateTableVisibility);
		};
	});

	const isMobile = $derived(listW > 0 && listW < 680);

	// Lowercase and without accents, so "almodovar" finds Almodóvar
	const plain = (s: string) => s.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase();

	const searchable = $derived(
		new Map(
			jpmdb.entries.map((e) => {
				const c = credits[e.tconst];
				const names = c ? [...c.directors, ...c.creators, ...c.cast.map((p) => p.name)] : [];
				return [
					e.id,
					{
						text: plain(`${e.title} ${e.genres.join(' ')} ${e.start_year ?? ''}`),
						people: names.map((name) => ({ name, text: plain(name) }))
					}
				];
			})
		)
	);
	const q = $derived(plain(query.trim()));

	/** Who in the credits matched, when the title itself does not explain the result. */
	function matchedPerson(id: string): string | undefined {
		const s = searchable.get(id);
		if (q.length < 3 || !s || s.text.includes(q)) return;
		return s.people.find((p) => p.text.includes(q))?.name;
	}

	const anyYear = $derived.by(() => {
		const list = jpmdb.entries.filter((e) => {
			if (formatFilter !== 'all') {
				if (formatFilter === 'TV') {
					if (e.format !== 'TV' && e.format !== 'Miniseries') return false;
				} else if (e.format !== formatFilter) {
					return false;
				}
			}
			if (eraFilter !== 'all' && e.age_bucket !== eraFilter) return false;
			if (q) {
				if (!searchable.get(e.id)?.text.includes(q) && !matchedPerson(e.id)) return false;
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

	const filtered = $derived(
		yearFilter === 'all' ? anyYear : anyYear.filter((e) => e.watched_year === yearFilter)
	);
	const elsewhere = $derived(q ? anyYear.length - filtered.length : 0);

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

{#snippet icon(genre: string)}
	<svg class="genre" viewBox="0 0 24 24" role="img" aria-label={genre}><path d={genreIcon(genre)} fill-rule="evenodd" /></svg>
{/snippet}

<div class="ledger" bind:clientWidth={listW}>
	<div class="ledger-controls">
		<input
			type="search"
			class="ledger-search"
			placeholder="Search title, director, or actor…"
			bind:value={query}
			oninput={resetList}
		/>

		<div class="ledger-selects">
			<Dropdown
				label="Year watched"
				options={YEARS}
				value={String(yearFilter)}
				onchange={(v) => {
					yearFilter = v === 'all' ? 'all' : Number(v);
					resetList();
				}}
			/>
			<Dropdown
				label="Type"
				options={TYPES}
				value={formatFilter}
				onchange={(v) => {
					formatFilter = v;
					resetList();
				}}
			/>
			<Dropdown
				label="Age when watched"
				options={ERAS}
				value={eraFilter}
				onchange={(v) => {
					eraFilter = v;
					resetList();
				}}
			/>
		</div>
	</div>

	<div class="ledger-status">
		<span>
			{filtered.length.toLocaleString()} {filtered.length === 1 ? 'watch' : 'watches'}
			{#if elsewhere}
				<button
					type="button"
					class="more-years"
					onclick={() => {
						yearFilter = 'all';
						resetList();
					}}>{elsewhere.toLocaleString()} more in other years</button
				>
			{/if}
		</span>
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
		<div class="vtable-head">
			<div class="vc-id">
				<button type="button" onclick={() => toggleSort('idx')}>
					Order {sortField === 'idx' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
				</button>
			</div>
			<div></div>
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
			{const person = $derived(matchedPerson(row.id))}
			{const genre = $derived(rankGenres(row)[0])}
			{#if isMobile}
				<button type="button" class="m-row" onclick={() => (detail.entry = row)}>
					{@render icon(genre)}
					<div class="m-main">
						<span class="m-title">{row.title}</span>
						<span class="m-sub">
							<span>{row.format === 'Film' ? 'Movie' : row.format}</span>
							{#if row.start_year}
								<span>· {row.start_year}</span>
							{/if}
							{#if person}
								<span>· <b>{person}</b></span>
							{/if}
						</span>
					</div>
					<div class="m-scores">
						<strong
							class="m-rating"
							style:color={row.rating >= 9
								? 'var(--hot)'
								: row.rating < 5
									? 'var(--blue)'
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
				</button>
			{:else}
				<div class="vtable-row">
					<div class="vc-id muted">{row.id}</div>
					{@render icon(genre)}
					<div class="vc-title">
						<button type="button" class="row-title" onclick={() => (detail.entry = row)}>
							{row.title}
						</button>
						{#if person}
							<span class="row-person"><b>{person}</b></span>
						{/if}
					</div>
					<div class="vc-type">
						{row.format === 'Film' ? 'Movie' : row.format}
					</div>
					<div class="vc-num muted">{row.start_year ?? '–'}</div>
					<div class="vc-bar">
						<div class="inline-score">
							<div class="inline-track">
								<div
									class="inline-fill"
									style:width="{row.rating * 10}%"
									style:background={row.rating >= 9
										? 'var(--hot)'
										: row.rating < 5
											? 'var(--blue)'
											: 'var(--ink)'}
								></div>
							</div>
							<strong class="score-val">{fmtRating(row.rating)}</strong>
						</div>
					</div>
					<div
						class="vc-num muted"
						title={row.imdb_is_season && row.season
							? `Season ${row.season} IMDb average`
							: 'IMDb rating'}
					>
						{fmtRating(row.imdb)}
					</div>
					<div class="vc-num" style:color={diffColor(row.imdb_diff)}>
						{fmtSigned(row.imdb_diff)}
					</div>
					<div class="vc-votes muted">{fmtVotes(row.votes)}</div>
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
		font-size: 1rem;
		color: var(--ink);
		background: transparent;
		border: none;
		border-bottom: 1px solid var(--ink-faint);
		padding: 0.45rem 0;
		outline: none;
		transition: border-color 150ms ease;
	}

	.ledger-search:focus {
		border-bottom-color: var(--hot);
	}

	.ledger-search::placeholder {
		color: var(--ink-faint);
	}

	/* Always one row: three equal columns on a phone */
	.ledger-selects {
		display: grid;
		grid-template-columns: repeat(3, minmax(0, 1fr));
		gap: 0.5rem;
		flex: 1 1 20rem;
		max-width: 26rem;
	}

	.ledger-status {
		display: flex;
		flex-wrap: wrap;
		justify-content: space-between;
		align-items: center;
		gap: 0.5rem 1rem;
		padding-block: 0.7rem;
		font-size: 0.88rem;
		color: var(--ink-muted);
	}

	.more-years {
		margin-left: 0.5rem;
		padding-block: 0.3rem;
		color: var(--blue);
		font-weight: 700;
		text-decoration: underline;
	}

	.m-sub b,
	.row-person b {
		color: var(--hot);
	}

	.mobile-sort {
		display: flex;
		align-items: center;
		gap: 0.85rem;
	}

	.ms-btn {
		font-size: 0.86rem;
		color: var(--ink-muted);
		padding: 0.15rem 0;
		border-bottom: 1.5px solid transparent;
	}

	.ms-btn.is-on {
		color: var(--ink);
		border-bottom-color: var(--hot);
	}

	/* Desktop grid */
	.vtable-head,
	.vtable-row {
		display: grid;
		grid-template-columns: 5rem 1.25rem minmax(0, 1fr) 6.5rem 3.5rem 8.25rem 3.5rem 3.5rem 4.2rem;
		align-items: center;
		gap: 0.6rem;
		padding-inline: 0.4rem;
	}

	.vtable-head {
		font-size: 0.84rem;
		color: var(--ink-muted);
		padding-block: 0.6rem;
		border-bottom: 1px solid var(--ink-faint);
	}

	@media (hover: hover) {
		.vtable-head button:hover {
			color: var(--hot);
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
		position: relative;
		padding-block: 0.62rem;
		border-bottom: 1px solid var(--rule);
		content-visibility: auto;
		contain-intrinsic-size: auto 46px;
	}

	@media (hover: hover) {
		.vtable-row:hover {
			background: #ebe6ff;
		}
	}

	.genre {
		align-self: center;
		width: 1.25rem;
		height: 1.25rem;
		flex: none;
		fill: var(--grape);
	}

	.vc-id {
		font-size: 0.86rem;
	}

	.vc-title {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		gap: 0.15rem 0.6rem;
		min-width: 0;
	}

	.row-title {
		font-size: 1.12rem;
		line-height: 1.28;
		text-align: left;
	}

	/* The whole row opens the title */
	.row-title::after {
		content: '';
		position: absolute;
		inset: 0;
	}

	.row-person {
		font-size: 0.83rem;
		color: var(--ink-faint);
		white-space: nowrap;
	}

	.vc-type {
		display: flex;
		align-items: center;
		gap: 0.35rem;
		font-size: 0.87rem;
		color: var(--ink-muted);
		white-space: nowrap;
	}

	.vc-num,
	.vc-votes {
		font-size: 0.90rem;
		text-align: right;
		white-space: nowrap;
	}

	.vc-bar {
		font-size: 0.92rem;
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
		width: 100%;
		text-align: left;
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
		font-size: 0.83rem;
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
		font-size: 1.10rem;
		font-weight: 600;
		line-height: 1.1;
	}

	.m-imdb {
		font-size: 0.80rem;
		color: var(--ink-muted);
		display: flex;
		gap: 0.3rem;
		white-space: nowrap;
	}
</style>
