<script lang="ts">
	import { onMount } from 'svelte';
	import { reveal } from '$lib/actions/reveal';
	import BarometerTimeline from '$lib/components/BarometerTimeline.svelte';
	import CrowdDivergence from '$lib/components/CrowdDivergence.svelte';
	import MediumSplit from '$lib/components/MediumSplit.svelte';
	import MoodSpectrum from '$lib/components/MoodSpectrum.svelte';
	import NostalgiaBarometer from '$lib/components/NostalgiaBarometer.svelte';
	import WatchLedger from '$lib/components/WatchLedger.svelte';
	import { fmtRating, imdbUrl, jpmdb } from '$lib/data';

	let lightMode = $state(false);
	let scrollProgress = $state(0);

	onMount(() => {
		lightMode = document.documentElement.dataset.theme === 'light';

		const onScroll = () => {
			const max = document.documentElement.scrollHeight - window.innerHeight;
			scrollProgress = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
		};
		onScroll();
		window.addEventListener('scroll', onScroll, { passive: true });
		return () => window.removeEventListener('scroll', onScroll);
	});

	function toggleTheme() {
		lightMode = !lightMode;
		if (lightMode) {
			document.documentElement.dataset.theme = 'light';
		} else {
			delete document.documentElement.dataset.theme;
		}
		try {
			localStorage.setItem('jpmdb-theme', lightMode ? 'light' : 'dark');
		} catch {}
	}

	const y2026 = jpmdb.yearly[jpmdb.yearly.length - 1];
</script>

<!-- Quiet scroll progress hairline -->
<div class="progress-rail" aria-hidden="true">
	<div class="progress-fill" style:transform="scaleX({scrollProgress})"></div>
</div>

<header class="masthead container">
	<a href="#top" class="brand serif">jpmdb</a>

	<nav class="masthead-nav mono" aria-label="Sections">
		<a href="#timeline">Timeline</a>
		<a href="#medium">Movies vs TV</a>
		<a href="#throwbacks">New vs Old</a>
		<a href="#imdb">vs IMDb</a>
		<a href="#genres">Genres</a>
		<a href="#list">List</a>
	</nav>

	<button
		type="button"
		class="theme-icon-btn"
		onclick={toggleTheme}
		aria-label={lightMode ? 'Switch to dark mode' : 'Switch to light mode'}
		title={lightMode ? 'Switch to dark mode' : 'Switch to light mode'}
	>
		{#if lightMode}
			<svg
				width="17"
				height="17"
				viewBox="0 0 24 24"
				fill="none"
				stroke="currentColor"
				stroke-width="1.75"
				stroke-linecap="round"
				stroke-linejoin="round"
				aria-hidden="true"
			>
				<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
			</svg>
		{:else}
			<svg
				width="17"
				height="17"
				viewBox="0 0 24 24"
				fill="none"
				stroke="currentColor"
				stroke-width="1.75"
				stroke-linecap="round"
				stroke-linejoin="round"
				aria-hidden="true"
			>
				<circle cx="12" cy="12" r="4" />
				<path d="M12 2v2" />
				<path d="M12 20v2" />
				<path d="m4.93 4.93 1.41 1.41" />
				<path d="m17.66 17.66 1.41 1.41" />
				<path d="M2 12h2" />
				<path d="M20 12h2" />
				<path d="m6.34 17.66-1.41 1.41" />
				<path d="m19.07 4.93-1.41 1.41" />
			</svg>
		{/if}
	</button>
</header>

<main id="top" class="container">
	<!-- Wrapped Opener -->
	<section class="hero">
		<div class="hero-top">
			<h1 class="hero-title serif">
				Your 2026 in <em>film &amp; TV.</em>
			</h1>

			<dl class="hero-stats">
				<div class="hero-stat">
					<dt class="mono">2026 watches</dt>
					<dd class="serif">{y2026.count}</dd>
				</div>
				<div class="hero-stat">
					<dt class="mono">2026 avg</dt>
					<dd class="serif">{fmtRating(y2026.mean, 2)}</dd>
				</div>
				<div class="hero-stat">
					<dt class="mono">Since 2016</dt>
					<dd class="serif">{jpmdb.meta.total_watches.toLocaleString()}</dd>
				</div>
			</dl>
		</div>

		<!-- Top 5 of 2026 Strip -->
		<div class="top5-wrap">
			<span class="mono top5-kicker">Top 5 of 2026</span>
			<ol class="top5-grid">
				{#each jpmdb.meta.top_latest as item, i}
					<li>
						<a
							class={['top5-card', i === 0 && 'is-first']}
							href={imdbUrl(item.tconst)}
							target="_blank"
							rel="noreferrer"
						>
							<span class="mono top5-rank">0{i + 1}</span>
							<div class="top5-body">
								<span class="serif top5-title">{item.title}</span>
								<span class="mono top5-year">{item.start_year ?? ''}</span>
							</div>
							<strong class="serif top5-score">{fmtRating(item.rating)}</strong>
						</a>
					</li>
				{/each}
			</ol>
		</div>
	</section>

	<!-- 01 Timeline -->
	<section id="timeline" class="chapter is-visible">
		<div class="chapter-head">
			<span class="chapter-num mono">01</span>
			<h2 class="chapter-title">Every watch in order</h2>
		</div>

		<BarometerTimeline />
	</section>

	<!-- 02 Movies vs TV -->
	<section id="medium" class="chapter" {@attach reveal}>
		<div class="chapter-head">
			<span class="chapter-num mono">02</span>
			<h2 class="chapter-title">Movies vs. TV</h2>
		</div>

		<MediumSplit />
	</section>

	<!-- 03 New vs Old -->
	<section id="throwbacks" class="chapter" {@attach reveal}>
		<div class="chapter-head">
			<span class="chapter-num mono">03</span>
			<h2 class="chapter-title">New vs. old</h2>
		</div>

		<NostalgiaBarometer />
	</section>

	<!-- 04 You vs IMDb -->
	<section id="imdb" class="chapter" {@attach reveal}>
		<div class="chapter-head">
			<span class="chapter-num mono">04</span>
			<h2 class="chapter-title">You vs. IMDb</h2>
		</div>

		<CrowdDivergence />
	</section>

	<!-- 05 Genres -->
	<section id="genres" class="chapter" {@attach reveal}>
		<div class="chapter-head">
			<span class="chapter-num mono">05</span>
			<h2 class="chapter-title">Your genres</h2>
		</div>

		<MoodSpectrum />
	</section>

	<!-- 06 Full List -->
	<section id="list" class="chapter" {@attach reveal}>
		<div class="chapter-head">
			<span class="chapter-num mono">06</span>
			<h2 class="chapter-title">Watch list</h2>
		</div>

		<WatchLedger />
	</section>
</main>

<style>
	.progress-rail {
		position: fixed;
		top: 0;
		left: 0;
		right: 0;
		height: 2px;
		background: transparent;
		z-index: 40;
		pointer-events: none;
	}

	.progress-fill {
		height: 100%;
		background: var(--vermilion);
		transform-origin: left;
		transition: transform 80ms linear;
	}

	.masthead {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 1.5rem;
		padding-block: 1.15rem;
		border-bottom: 1px solid var(--rule);
	}

	.brand {
		font-size: 1.45rem;
		font-weight: 500;
		letter-spacing: -0.02em;
		text-decoration: none;
	}

	.masthead-nav {
		display: flex;
		flex-wrap: wrap;
		gap: 0.35rem 1.35rem;
		font-size: 0.72rem;
		color: var(--ink-muted);
	}

	.masthead-nav a {
		text-decoration: none;
	}

	@media (hover: hover) {
		.masthead-nav a:hover {
			color: var(--vermilion);
		}
	}

	.theme-icon-btn {
		display: inline-flex;
		align-items: center;
		justify-content: center;
		width: 2.1rem;
		height: 2.1rem;
		border-radius: 999px;
		border: 1px solid var(--rule);
		color: var(--ink-muted);
		transition:
			color 150ms ease,
			border-color 150ms ease,
			background-color 150ms ease;
	}

	@media (hover: hover) {
		.theme-icon-btn:hover {
			color: var(--vermilion);
			border-color: var(--vermilion);
			background: var(--paper-deep);
		}
	}

	/* Wrapped Hero */
	.hero {
		padding-block: clamp(2.25rem, 5vw, 4.25rem) clamp(2rem, 4.5vw, 3.25rem);
	}

	.hero-top {
		display: flex;
		flex-wrap: wrap;
		align-items: flex-end;
		justify-content: space-between;
		gap: 1.5rem 2.5rem;
	}

	.hero-title {
		font-weight: 400;
		font-size: clamp(2.5rem, 6vw, 4.5rem);
		line-height: 1.02;
		letter-spacing: -0.03em;
		margin: 0;
	}

	.hero-title em {
		font-style: italic;
		color: var(--vermilion);
	}

	.hero-stats {
		display: flex;
		flex-wrap: wrap;
		gap: 1rem 2.1rem;
		margin: 0;
	}

	.hero-stat {
		display: flex;
		flex-direction: column-reverse;
		gap: 0.12rem;
	}

	.hero-stat dt {
		font-size: 0.68rem;
		letter-spacing: 0.1em;
		text-transform: uppercase;
		color: var(--ink-muted);
	}

	.hero-stat dd {
		margin: 0;
		font-size: clamp(1.65rem, 2.8vw, 2.2rem);
		line-height: 1;
		letter-spacing: -0.02em;
		color: var(--ink);
	}

	.top5-wrap {
		margin-top: clamp(2rem, 4vw, 3rem);
	}

	.top5-kicker {
		display: block;
		font-size: 0.7rem;
		letter-spacing: 0.14em;
		text-transform: uppercase;
		color: var(--vermilion);
		margin-bottom: 0.85rem;
	}

	.top5-grid {
		list-style: none;
		margin: 0;
		padding: 0;
		display: grid;
		grid-template-columns: repeat(5, minmax(0, 1fr));
		gap: 0.85rem;
	}

	.top5-card {
		height: 100%;
		display: flex;
		flex-direction: column;
		gap: 0.45rem;
		padding: 1rem 1.05rem;
		background: linear-gradient(180deg, rgba(240, 109, 79, 0.06) 0%, var(--paper-deep) 55%);
		border: 1px solid var(--rule);
		border-top: 2px solid var(--vermilion);
		border-radius: 4px;
		text-decoration: none;
		transition: border-color 160ms ease, transform 160ms ease;
	}

	.top5-card.is-first {
		background: linear-gradient(180deg, rgba(240, 109, 79, 0.14) 0%, var(--paper-deep) 68%);
	}

	@media (hover: hover) {
		.top5-card:hover {
			border-color: var(--vermilion);
			transform: translateY(-2px);
		}
	}

	.top5-rank {
		font-size: 0.68rem;
		color: var(--ink-faint);
	}

	.top5-body {
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
		min-width: 0;
	}

	.top5-title {
		font-size: 1.04rem;
		line-height: 1.24;
		color: var(--ink);
	}

	.top5-year {
		font-size: 0.72rem;
		color: var(--ink-muted);
	}

	.top5-score {
		margin-top: auto;
		padding-top: 0.55rem;
		font-size: 1.35rem;
		font-weight: 500;
		line-height: 1;
		color: var(--vermilion);
		align-self: flex-end;
	}

	@media (max-width: 980px) {
		.top5-grid {
			grid-template-columns: repeat(2, minmax(0, 1fr));
		}
	}

	@media (max-width: 580px) {
		.top5-grid {
			grid-template-columns: 1fr;
			gap: 0.55rem;
		}

		.top5-card {
			flex-direction: row;
			align-items: center;
			gap: 0.85rem;
			padding: 0.8rem 0.95rem;
			border-top: 1px solid var(--rule);
			border-left: 2.5px solid var(--vermilion);
			background: linear-gradient(90deg, rgba(240, 109, 79, 0.08) 0%, var(--paper-deep) 45%);
		}

		.top5-card.is-first {
			background: linear-gradient(90deg, rgba(240, 109, 79, 0.16) 0%, var(--paper-deep) 55%);
		}

		.top5-rank {
			font-size: 0.74rem;
			color: var(--vermilion);
			flex-shrink: 0;
		}

		.top5-body {
			flex: 1;
			gap: 0.1rem;
		}

		.top5-score {
			margin-top: 0;
			padding-top: 0;
			align-self: center;
			font-size: 1.25rem;
			flex-shrink: 0;
		}
	}

	@media (max-width: 860px) {
		.masthead-nav {
			display: none;
		}
	}
</style>
