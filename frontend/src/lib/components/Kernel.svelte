<script lang="ts">
	import type { Tier } from '$lib/stats';

	let { kind, size = 1, turn = 0 }: { kind: Tier; size?: number; turn?: number } = $props();
</script>

<!-- One watch. Golden = loved, popped = fine, burnt = never popped. -->
<g transform="rotate({turn.toFixed(0)}) scale({size})" class={kind}>
	{#if kind === 'burnt'}
		<path class="body" d="M0-7C6-6 7 2 5 6 2 8-2 8-5 6-7 2-6-6 0-7Z" />
		<path class="crease" d="M-2.5-2Q-3.5 1-2.5 3" />
	{:else}
		<path
			class="body"
			d="M-9-2C-12-9-4-12-1-8 2-13 11-10 8-3 13 0 10 9 4 7 2 12-7 12-7 6-12 5-12 0-9-2Z"
		/>
		<path class="crease" d="M-3-3Q0-1 1-5M2 2Q4 0 6 2M-4 3Q-1 2-1 6" />
	{/if}
</g>

<style>
	.body {
		stroke: var(--grape);
		stroke-width: 1;
	}
	.crease {
		fill: none;
		stroke: var(--grape);
		stroke-width: 1.1;
		stroke-linecap: round;
		opacity: 0.55;
	}
	.golden .body {
		fill: var(--butter);
	}
	.popped .body {
		fill: var(--corn);
	}
	.burnt .body {
		fill: var(--grape);
		stroke: var(--burnt-edge, #9d8fd0);
	}
	.burnt .crease {
		stroke: #9d8fd0;
		opacity: 1;
	}
</style>
