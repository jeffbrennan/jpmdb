<script lang="ts">
	import { reveal } from '$lib/actions/reveal';
	import { fmtRating } from '$lib/data';
	import { detail } from '$lib/detail.svelte';
	import { watches } from '$lib/stats';
	import type { WatchEntry } from '$lib/types';

	type Rated = WatchEntry & { imdb: number; imdb_diff: number };
	const rated = watches.filter((e): e is Rated => e.imdb !== null && e.imdb_diff !== null);
	const ranked = [...rated].sort((a, b) => b.imdb_diff - a.imdb_diff);
	const groups = [
		{ title: 'You liked these more', rows: ranked.slice(0, 5), color: 'var(--blue)' },
		{ title: 'You liked these less', rows: ranked.slice(-5).reverse(), color: 'var(--hot)' }
	];
</script>

{#each groups as g}
	<div class="group" style:--c={g.color} {@attach reveal}>
		<h3>{g.title}</h3>
		<ul>
			{#each g.rows as e, i}
				<li>
					<button onclick={() => (detail.entry = e)}>{e.title}</button>
					<div class="track">
						<div
							class={['pull', (e.imdb_diff < 0) && 'left']}
							style:left="{Math.min(e.rating, e.imdb) * 10}%"
							style:width="{Math.abs(e.imdb_diff) * 10}%"
							style:transition-delay="{i * 90}ms"
						></div>
						<span class="imdb" style:left="{e.imdb * 10}%">{fmtRating(e.imdb)}</span>
						<b style:left="{e.rating * 10}%">{fmtRating(e.rating)}</b>
					</div>
				</li>
			{/each}
		</ul>
	</div>
{/each}
<div class="key">
	<span><i class="k-you"></i>You</span>
	<span><i class="k-imdb"></i>IMDb</span>
</div>

<style>
	.group + .group {
		margin-top: 2rem;
	}
	h3 {
		font-size: 1.25rem;
		margin-bottom: 0.6rem;
	}
	li {
		padding-block: 0.4rem;
	}
	button {
		text-align: left;
		font-size: 0.98rem;
	}
	.track {
		position: relative;
		height: 1.9rem;
		margin-top: 0.15rem;
		margin-inline: 1.1rem;
		background: linear-gradient(var(--rule), var(--rule)) 0 50% / 100% 2px no-repeat;
	}
	.pull {
		position: absolute;
		top: calc(50% - 5px);
		height: 10px;
		background: var(--c);
		transform: scaleX(0);
		transform-origin: left;
		transition: transform 800ms var(--ease);
	}
	.pull.left {
		transform-origin: right;
	}
	:global(.is-visible) .pull {
		transform: none;
	}
	b,
	.imdb {
		position: absolute;
		top: 0;
		translate: -50% 0;
		width: 2.2rem;
		height: 1.9rem;
		display: grid;
		place-items: center;
		border-radius: 99px;
		font-size: 0.9rem;
	}
	b {
		background: var(--c);
		color: var(--corn);
	}
	.imdb {
		background: var(--butter);
		border: 2px solid var(--grape);
	}
	.key {
		margin-top: 1.25rem;
	}
	.key i {
		width: 1.3rem;
		height: 1rem;
		border-radius: 9px;
		border: 2px solid var(--grape);
	}
	.k-you {
		background: var(--grape);
	}
</style>
