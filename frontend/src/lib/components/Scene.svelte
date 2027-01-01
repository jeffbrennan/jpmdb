<script lang="ts">
	import type { Snippet } from 'svelte';

	let {
		id,
		tone,
		title,
		lead,
		wide = false,
		join = false,
		children
	}: {
		id: string;
		tone: string;
		title: string;
		lead?: Snippet;
		/** Heading above the content on desktop instead of beside it. */
		wide?: boolean;
		/** Same color as the scene above, so no scalloped edge. */
		join?: boolean;
		children: Snippet;
	} = $props();
</script>

<section {id} class={[`scene tone-${tone}`, join && 'join']}>
	<div class={['inner', wide && 'wide']}>
		<header>
			<h2>{title}</h2>
			{#if lead}<p>{@render lead()}</p>{/if}
		</header>
		<div class="content">{@render children()}</div>
	</div>
</section>

<style>
	.scene {
		position: relative;
		padding-block: clamp(3.5rem, 9vw, 7rem) clamp(5rem, 11vw, 8.5rem);
	}

	/* Theatre-curtain scallops over the scene above */
	.scene:not(.join)::before {
		content: '';
		position: absolute;
		z-index: 1;
		inset: auto 0 calc(100% - 1px);
		height: 20px;
		background: var(--field);
		mask: radial-gradient(circle at 50% 100%, #000 19.5px, transparent 20px) 50% 0 / 40px 20px
			repeat-x;
	}

	.join {
		padding-top: 1rem;
	}

	.inner {
		max-width: 76rem;
		margin-inline: auto;
		padding-inline: var(--gutter);
	}

	h2 {
		font-size: clamp(2.7rem, 12vw, 4.6rem);
		line-height: 0.96;
		text-wrap: balance;
	}

	p {
		margin-top: 1.1rem;
		font-size: 1.15rem;
		max-width: 32ch;
		text-wrap: pretty;
	}

	header {
		margin-bottom: 2rem;
	}

	@media (min-width: 900px) {
		.inner:not(.wide) {
			display: grid;
			grid-template-columns: 5fr 7fr;
			gap: 4rem;
			align-items: start;
		}
		.inner:not(.wide) header {
			position: sticky;
			top: 5rem;
		}
		p {
			margin-top: 1.5rem;
			font-size: 1.3rem;
		}
		.content {
			min-width: 0;
		}
		h2 {
			font-size: clamp(3.6rem, 6vw, 5.4rem);
		}
	}
</style>
