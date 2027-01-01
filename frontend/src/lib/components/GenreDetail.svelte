<script lang="ts">
	import Sheet from '$lib/components/Sheet.svelte';
	import WatchRows from '$lib/components/WatchRows.svelte';
	import YearLine from '$lib/components/YearLine.svelte';
	import { jpmdb } from '$lib/data';
	import { compare, YEAR } from '$lib/stats';

	let { genre, icon: path, onclose }: { genre: string; icon: string; onclose: () => void } = $props();

	const all = $derived(jpmdb.entries.filter((e) => e.genres.includes(genre)));
	const now = $derived(
		all.filter((e) => e.watched_year === YEAR).sort((a, b) => b.rating - a.rating)
	);

	const stats = $derived(compare(now, all.filter((e) => e.watched_year < YEAR)));
</script>

<Sheet title={genre} {onclose}>
	{#snippet icon()}
		<svg viewBox="0 0 24 24" aria-hidden="true"><path d={path} fill-rule="evenodd" /></svg>
	{/snippet}

	<dl class="stats">
		{#each stats as s}
			<div><dt>{s.label}</dt><dd class="display">{s.now}</dd><dd class="note">usually {s.usual}</dd></div>
		{/each}
	</dl>

	<h3>Average score by year</h3>
	<YearLine entries={all} />

	<h3>{now.length} watched in {YEAR}</h3>
	<WatchRows entries={now} />
</Sheet>
