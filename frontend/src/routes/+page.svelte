<script lang="ts">
	import GenreRanges from '$lib/components/GenreRanges.svelte';
	import HorrorGhosts from '$lib/components/HorrorGhosts.svelte';
	import OldVsNew from '$lib/components/OldVsNew.svelte';
	import PlaybackStrip from '$lib/components/PlaybackStrip.svelte';
	import PopcornHero from '$lib/components/PopcornHero.svelte';
	import Scene from '$lib/components/Scene.svelte';
	import TitleDetail from '$lib/components/TitleDetail.svelte';
	import TopFive from '$lib/components/TopFive.svelte';
	import ToughestYear from '$lib/components/ToughestYear.svelte';
	import TvFadeout from '$lib/components/TvFadeout.svelte';
	import VersusCrowd from '$lib/components/VersusCrowd.svelte';
	import WatchLedger from '$lib/components/WatchLedger.svelte';
	import WeddingInvite from '$lib/components/WeddingInvite.svelte';
	import YearInOrder from '$lib/components/YearInOrder.svelte';
	import { fmtRating, jpmdb } from '$lib/data';
	import { detail } from '$lib/detail.svelte';
	import { isShow, watches, YEAR } from '$lib/stats';

	// Headlines are written for 2026's story; the figures come from the data.
	const now = jpmdb.yearly[jpmdb.yearly.length - 1];
	const horror = watches.filter((e) => e.genres.includes('Horror'));
	const tvPeak = jpmdb.yearly.reduce((a, b) => (b.tv_count >= a.tv_count ? b : a));
</script>

<main>
	<PopcornHero />

	<Scene id="order" tone="blue" title="Everything you watched" wide join>
		<YearInOrder />
	</Scene>

	<Scene id="years" tone="pink" title="Your lowest rated year">
		{#snippet lead()}Your average score was {fmtRating(now.mean, 2)}, the lowest since 2016.{/snippet}
		<ToughestYear />
	</Scene>

	<Scene id="genres" tone="lilac" title="Scores by genre">
		{#snippet lead()}Mystery, horror, and thrillers were all below your usual.{/snippet}
		<GenreRanges />
	</Scene>

	<Scene id="horror" tone="grape" title="Horror was hit or miss">
		{#snippet lead()}You gave {horror.filter((e) => e.rating >= 9).length} of them a 9 or higher and {horror.filter((e) => e.rating < 5).length} of them less than a 5.{/snippet}
		<HorrorGhosts />
	</Scene>

	<Scene id="old" tone="mint" title="Old vs. new" join>
		{#snippet lead()}You rated older stuff {fmtRating((now.nostalgia_mean ?? 0) - (now.new_mean ?? 0))} points higher than new releases.{/snippet}
		<OldVsNew />
	</Scene>

	<Scene id="tv" tone="green" title="You watched a lot less TV">
		{#snippet lead()}You watched {watches.filter(isShow).length} shows this year. In {tvPeak.year} you watched {tvPeak.tv_count}.{/snippet}
		<TvFadeout />
	</Scene>

	<Scene id="crowd" tone="butter" title="You vs. IMDb">
		{#snippet lead()}These are the ones you disagreed on the most.{/snippet}
		<VersusCrowd />
	</Scene>

	<Scene id="top" tone="blue" title="Your top 5" wide>
		<TopFive />
	</Scene>

	<Scene id="list" tone="white" title="Full list" wide>
		<WatchLedger />
	</Scene>

	<Scene id="invite" tone="pink" title="One last thing" wide>
		<WeddingInvite />
	</Scene>
</main>

<PlaybackStrip />

{#if detail.entry}
	<TitleDetail bind:entry={detail.entry} onclose={() => (detail.entry = null)} />
{/if}

<style>
	/* Posters and tapes animate in from outside the screen. Clipping here, not on
	   body, because body's overflow applies to the viewport and phones still widen. */
	main {
		overflow-x: clip;
	}
	:global(#old) {
		padding-top: clamp(6.5rem, 15vw, 11rem);
	}
</style>
