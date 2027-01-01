<script lang="ts">
	import Kernel from '$lib/components/Kernel.svelte';
	import Sheet from '$lib/components/Sheet.svelte';
	import WatchRows from '$lib/components/WatchRows.svelte';
	import { fmtRating, fmtSigned, imdbUrl, jpmdb, loadCredits } from '$lib/data';
	import { tier } from '$lib/stats';
	import type { Title, TitleCredits, WatchEntry } from '$lib/types';

	let { entry = $bindable(), onclose }: { entry: Title; onclose: () => void } = $props();

	let body = $state<HTMLElement>();
	let credits = $state.raw<Record<string, TitleCredits>>({});
	loadCredits().then(
		(c) => (credits = c),
		() => {} // the rest of the sheet still works without credits
	);

	const watch = $derived('rating' in entry ? entry : null); // null for the wedding picks
	const isShow = $derived(entry.format === 'TV' || entry.format === 'Miniseries');
	const people = $derived(credits[entry.tconst]);
	const sameYear = $derived(jpmdb.entries.filter((e) => e.watched_year === watch?.watched_year));
	const rank = $derived(sameYear.filter((e) => watch && e.rating > watch.rating).length + 1);

	const facts = $derived.by(() => {
		const m = entry.runtime_minutes;
		const length = m && [m >= 60 && `${Math.floor(m / 60)}h`, m % 60 && `${m % 60}m`].filter(Boolean).join(' ');
		const type = { Film: 'Movie', TV: 'TV show' }[entry.format as string] ?? entry.format;
		return [
			{ label: 'Directed by', value: people?.directors.join(', ') },
			{ label: 'Created by', value: isShow && people?.creators.join(', ') },
			{ label: 'Type', value: type },
			{ label: isShow ? 'First aired' : 'Released', value: entry.start_year },
			{ label: isShow ? 'Episode length' : 'Length', value: length },
			{ label: entry.genres.length > 1 ? 'Genres' : 'Genre', value: entry.genres.join(', ') },
			{ label: 'Watched', value: watch && `${ordinal(watch.watched_order)} of ${sameYear.length} in ${watch.watched_year}` }
		].filter((f) => f.value);
	});

	const plural = new Intl.PluralRules('en', { type: 'ordinal' });
	function ordinal(n: number) {
		return n + ({ one: 'st', two: 'nd', few: 'rd' }[plural.select(n) as string] ?? 'th');
	}

	const byRating = (a: WatchEntry, b: WatchEntry) => b.rating - a.rating;
	const again = $derived(
		jpmdb.entries.filter((e) => e.tconst === entry.tconst && e.id !== watch?.id).sort(byRating)
	);
	const sameDirector = $derived(
		jpmdb.entries
			.filter(
				(e) =>
					e.tconst !== entry.tconst &&
					credits[e.tconst]?.directors.some((d) => people?.directors.includes(d))
			)
			.sort(byRating)
	);

	// Tapping a related title swaps this sheet to it, starting from the top
	$effect(() => {
		void entry;
		body?.closest('dialog')?.scrollTo(0, 0);
	});
</script>

<Sheet title={entry.title} {onclose}>
	{#snippet icon()}
		{#if watch}
			{const kind = $derived(tier(watch.rating))}
			<svg viewBox="-13 -13 26 26" aria-hidden="true"><Kernel {kind} size={kind === 'burnt' ? 1.3 : 1} /></svg>
		{:else}
			<svg viewBox="-17 -17 34 34" aria-hidden="true"><path d="M0 15C-26-2-13-19 0-7 13-19 26-2 0 15Z" fill="var(--hot)" /></svg>
		{/if}
	{/snippet}

	<div bind:this={body}>
		<dl class="stats">
			{#if watch}
				<div>
					<dt>You</dt>
					<dd class="display">{fmtRating(watch.rating)}</dd>
					<dd class="note">#{rank} in {watch.watched_year}</dd>
				</div>
			{/if}
			{#if entry.imdb !== null}
				<div>
					<dt>IMDb{watch?.imdb_is_season ? ` · S${watch.season}` : ''}</dt>
					<dd class="display">{fmtRating(entry.imdb)}</dd>
					<dd class="note">{entry.votes?.toLocaleString('en-US')} ratings</dd>
				</div>
				{#if watch}
					<div>
						<dt>Difference</dt>
						<dd class="display">{fmtSigned(watch.imdb_diff)}</dd>
					</div>
				{/if}
			{/if}
		</dl>

		<dl class="facts">
			{#each facts as f (f.label)}
				<dt>{f.label}</dt><dd>{f.value}</dd>
			{/each}
		</dl>

		{#if people?.cast.length}
			<h3>Cast</h3>
			<ul>
				{#each people.cast.slice(0, 6) as c}
					<li><b>{c.name}</b>{#if c.role}<span>{c.role}</span>{/if}</li>
				{/each}
			</ul>
		{/if}

		<a class="imdb" href={imdbUrl(entry.tconst)} target="_blank" rel="noreferrer">View on IMDb</a>

		{#if again.length}
			<h3>{isShow ? 'Other seasons you watched' : 'Other times you watched it'}</h3>
			<WatchRows entries={again} years />
		{/if}
		{#if sameDirector.length}
			<h3>More you watched from {people.directors.join(' or ')}</h3>
			<WatchRows entries={sameDirector} years />
		{/if}
	</div>
</Sheet>

<style>
	.facts {
		display: grid;
		grid-template-columns: auto 1fr;
		gap: 0.45rem 1.1rem;
		margin: 1.5rem 0 0;
		line-height: 1.3;
	}
	.facts dt {
		color: var(--ink-muted);
	}
	.facts dd {
		margin: 0;
		font-weight: 600;
	}
	ul {
		display: grid;
		grid-template-columns: 1fr 1fr;
		gap: 0.7rem 1rem;
	}
	li {
		line-height: 1.25;
	}
	li span {
		display: block;
		font-size: 0.9rem;
		color: var(--ink-muted);
	}
	.imdb {
		display: block;
		margin-top: 1.75rem;
		padding: 0.85rem;
		border-radius: 999px;
		background: var(--butter);
		color: var(--grape);
		font-weight: 700;
		text-align: center;
		text-decoration: none;
	}
</style>
