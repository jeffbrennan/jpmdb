<script lang="ts">
	import Sheet from '$lib/components/Sheet.svelte';
	import WatchRows from '$lib/components/WatchRows.svelte';
	import { jpmdb } from '$lib/data';
	import { genreIcon } from '$lib/genres';
	import { compare, isShow } from '$lib/stats';

	let { year, onclose }: { year: number; onclose: () => void } = $props();

	const shows = jpmdb.entries.filter(isShow);
	const now = $derived(
		shows.filter((e) => e.watched_year === year).sort((a, b) => b.rating - a.rating)
	);
	const stats = $derived(compare(now, shows.filter((e) => e.watched_year !== year)));
</script>

<Sheet title="TV in {year}" {onclose}>
	{#snippet icon()}
		<svg viewBox="0 0 24 24" aria-hidden="true"><path d={genreIcon('Reality-TV')} fill-rule="evenodd" /></svg>
	{/snippet}

	<dl class="stats">
		{#each stats as s}
			<div><dt>{s.label}</dt><dd class="display">{s.now}</dd><dd class="note">usually {s.usual}</dd></div>
		{/each}
	</dl>

	<h3>{now.length} shows watched</h3>
	<WatchRows entries={now} />
</Sheet>
