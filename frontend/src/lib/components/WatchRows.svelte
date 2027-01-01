<script lang="ts">
	import Kernel from '$lib/components/Kernel.svelte';
	import { fmtRating } from '$lib/data';
	import { detail } from '$lib/detail.svelte';
	import { tier } from '$lib/stats';
	import type { WatchEntry } from '$lib/types';

	let { entries, years = false }: { entries: WatchEntry[]; years?: boolean } = $props();
</script>

<ol>
	{#each entries as e (e.id)}
		{const kind = $derived(tier(e.rating))}
		<li>
			<svg viewBox="-13 -13 26 26" aria-hidden="true"><Kernel {kind} size={kind === 'burnt' ? 1.3 : 1} /></svg>
			<button onclick={() => (detail.entry = e)}>{e.title}{#if years}{' '}<small>{e.watched_year}</small>{/if}</button>
			<b>{fmtRating(e.rating)}</b>
		</li>
	{/each}
</ol>

<style>
	li {
		display: grid;
		grid-template-columns: 1.25rem 1fr auto;
		align-items: center;
		gap: 0.65rem;
		padding-block: 0.28rem;
		line-height: 1.2;
	}
	button {
		padding-block: 0.3rem;
		text-align: left;
	}
	small {
		color: var(--ink-muted);
	}
</style>
