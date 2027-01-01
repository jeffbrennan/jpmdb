<script lang="ts">
	import { fmtRating } from '$lib/data';
	import type { Spread } from '$lib/stats';

	let {
		data,
		usual = null,
		delay = 0
	}: { data: Spread; usual?: number | null; delay?: number } = $props();

	// Shared 4–9 scale
	const pct = (r: number) => ((r - 4) / 5) * 100;
</script>

<div class="row">
	<div class="track">
		<div
			class="bar"
			style:left="{pct(data.lo)}%"
			style:width="{pct(data.hi) - pct(data.lo)}%"
			style:transition-delay="{delay}ms"
		></div>
		{#if usual !== null}<i class="usual" style:left="{pct(usual)}%"></i>{/if}
		<i class="avg" style:left="{pct(data.mid)}%"></i>
	</div>
	<b>{fmtRating(data.mid)}</b>
</div>

<style>
	.row {
		display: grid;
		grid-template-columns: 1fr 2.1rem;
		align-items: center;
		gap: 0.5rem;
	}
	.track {
		position: relative;
		height: 1.5rem;
		background: linear-gradient(var(--rule), var(--rule)) 0 50% / 100% 2px no-repeat;
	}
	.bar {
		position: absolute;
		inset-block: 0.15rem;
		border-radius: 99px;
		background: var(--bar, var(--blue));
		clip-path: inset(0 100% 0 0);
		transition: clip-path 900ms var(--ease);
	}
	:global(.is-visible) .bar {
		clip-path: inset(0);
	}
	.avg {
		position: absolute;
		top: calc(50% - 0.5rem);
		width: 1rem;
		height: 1rem;
		translate: -50% 0;
		border-radius: 50%;
		background: var(--corn);
		border: 3px solid var(--grape);
	}
	.usual {
		position: absolute;
		inset-block: -0.15rem;
		width: 5px;
		translate: -50% 0;
		border-radius: 3px;
		background: var(--pink);
		box-shadow: 0 0 0 2px var(--grape);
	}
	b {
		font-family: var(--display);
		font-weight: 400;
		font-size: 1.15rem;
		text-align: right;
	}
</style>
