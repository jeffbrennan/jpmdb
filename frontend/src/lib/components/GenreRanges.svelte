<script lang="ts">
	import { reveal } from '$lib/actions/reveal';
	import GenreDetail from '$lib/components/GenreDetail.svelte';
	import SpreadBar from '$lib/components/SpreadBar.svelte';
	import { jpmdb } from '$lib/data';
	import { genreIcon } from '$lib/genres';
	import { mean, spread, watches, YEAR } from '$lib/stats';

	const MIN = 17;

	const byGenre = (g: string) => watches.filter((e) => e.genres.includes(g));
	const rows = jpmdb.genres
		.filter((g) => g.genre !== 'Short' && byGenre(g.genre).length >= MIN)
		.map((g) => ({
			genre: g.genre,
			data: spread(byGenre(g.genre)),
			usual: mean(
				jpmdb.entries
					.filter((e) => e.watched_year < YEAR && e.genres.includes(g.genre))
					.map((e) => e.rating)
			)
		}))
		.sort((a, b) => b.data.mid - a.data.mid);

	let open = $state<string | null>(null);
</script>

<p>Tap a genre to see everything in it.</p>
<div {@attach reveal}>
	<ul>
		{#each rows as r, i}
			<li>
				<button aria-haspopup="dialog" onclick={() => (open = r.genre)}>
					<svg viewBox="0 0 24 24" aria-hidden="true"><path d={genreIcon(r.genre)} fill-rule="evenodd" /></svg>
					<span>{r.genre} <small>{r.data.count}</small></span>
					<SpreadBar data={r.data} usual={r.usual} delay={i * 70} />
				</button>
			</li>
		{/each}
	</ul>
	<div class="key">
		<span><i class="k-bar"></i>Middle half</span>
		<span><i class="k-avg"></i>{YEAR} average</span>
		<span><i class="k-usual"></i>Usual</span>
	</div>
</div>

{#if open}
	<GenreDetail genre={open} icon={genreIcon(open)} onclose={() => (open = null)} />
{/if}

<style>
	p {
		margin-bottom: 0.6rem;
		color: var(--ink-muted);
	}
	button {
		width: 100%;
		text-align: left;
		display: grid;
		grid-template-columns: 1.5rem 6.9rem 1fr;
		gap: 0.5rem;
		align-items: center;
		padding-block: 0.45rem;
	}
	svg {
		width: 1.4rem;
		fill: var(--grape);
	}
	button > span {
		font-weight: 700;
		white-space: nowrap;
	}
	small {
		font-weight: 400;
		color: var(--ink-muted);
		font-size: 0.85rem;
	}
	.key {
		margin-top: 1.1rem;
		column-gap: 1rem;
	}
	.k-bar {
		width: 1.5rem;
		height: 0.8rem;
		border-radius: 9px;
		background: var(--blue);
	}
	.k-avg {
		width: 1rem;
		height: 1rem;
		border-radius: 50%;
		background: var(--corn);
		border: 3px solid var(--grape);
	}
	.k-usual {
		width: 5px;
		height: 1.1rem;
		border-radius: 3px;
		background: var(--pink);
		box-shadow: 0 0 0 2px var(--grape);
	}
</style>
