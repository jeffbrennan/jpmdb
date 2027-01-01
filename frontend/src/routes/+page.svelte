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
	<div class="masthead-left">
		<a href="#top" class="brand serif">jpmdb</a>
		<span class="mono masthead-span">2016 — {jpmdb.meta.latest_year}</span>
	</div>

	<nav class="masthead-nav mono" aria-label="Chapters">
		<a href="#timeline">01 Timeline</a>
		<a href="#medium">02 Movies vs TV</a>
		<a href="#throwbacks">03 Throwbacks</a>
		<a href="#imdb">04 vs IMDb</a>
		<a href="#genres">05 Genres</a>
		<a href="#list">06 Full List</a>
	</nav>

	<button
		class="theme-btn mono"
		onclick={toggleTheme}
		aria-label={lightMode ? 'Switch to dark mode' : 'Switch to light mode'}
	>
		{lightMode ? 'Dark' : 'Light'}
	</button>
</header>

<main id="top" class="container">
	<!-- Wrapped Opener -->
	<section class="hero">
		<p class="chapter-kicker">Your 2026 Recap · {jpmdb.meta.total_watches.toLocaleString()} Watches Since 2016</p>
		<h1 class="hero-title serif">
			Your year in <em>film &amp; TV.</em>
		</h1>
		<p class="hero-lead">
			You logged <strong>{y2026.count}</strong> watches in 2026 and averaged
			<strong>{fmtRating(y2026.mean, 2)}</strong> — your toughest grading year yet.
		</p>

		<!-- Top 5 of 2026 Strip -->
		<div class="top5-wrap">
			<span class="mono top5-kicker">Your top 5 of 2026</span>
			<ol class="top5-grid">
				{#each jpmdb.meta.top_latest as item, i}
					<li>
						<a
							class="top5-card"
							href={imdbUrl(item.tconst)}
							target="_blank"
							rel="noreferrer"
						>
							<span class="mono top5-rank">0{i + 1}</span>
							<span class="serif top5-title">{item.title}</span>
							<span class="mono top5-meta">
								<span>{item.start_year ?? ''}</span>
								<strong class="top5-score">{fmtRating(item.rating)}</strong>
							</span>
						</a>
					</li>
				{/each}
			</ol>
		</div>
	</section>

	<!-- 01 · Timeline -->
	<section id="timeline" class="chapter is-visible">
		<div class="chapter-head">
			<p class="chapter-kicker">01 · Your Timeline</p>
			<h2 class="chapter-title">
				Eleven years of ratings, <em>in the order you watched them.</em>
			</h2>
			<p class="chapter-sub">
				From your warmest year in 2017 (<strong>7.69</strong>) down to 2026’s
				<strong>{fmtRating(y2026.mean, 2)}</strong>. Click any year to zoom in on hot streaks and slumps.
			</p>
		</div>

		<BarometerTimeline />
	</section>

	<!-- 02 · Movies vs TV -->
	<section id="medium" class="chapter" {@attach reveal}>
		<div class="chapter-head">
			<p class="chapter-kicker">02 · Movies vs. TV</p>
			<h2 class="chapter-title">
				You barely watched TV in 2026 — yet <em>you still liked it more than movies.</em>
			</h2>
			<p class="chapter-sub">
				TV dropped to just <strong>{Math.round((y2026.tv_count / y2026.count) * 100)}%</strong> of
				your list, but beat movies every single year on record.
			</p>
		</div>

		<MediumSplit />
	</section>

	<!-- 03 · New Releases vs Throwbacks -->
	<section id="throwbacks" class="chapter" {@attach reveal}>
		<div class="chapter-head">
			<p class="chapter-kicker">03 · New vs. Old</p>
			<h2 class="chapter-title">
				In 2026, <em>older movies beat new releases.</em>
			</h2>
			<p class="chapter-sub">
				You watched more throwbacks (16+ years old) than ever before — and rated them
				<strong>{fmtRating(y2026.nostalgia_mean, 2)}</strong> compared to
				<strong>{fmtRating(y2026.new_mean, 2)}</strong> for new releases.
			</p>
		</div>

		<NostalgiaBarometer />
	</section>

	<!-- 04 · You vs IMDb -->
	<section id="imdb" class="chapter" {@attach reveal}>
		<div class="chapter-head">
			<p class="chapter-kicker">04 · You vs. IMDb</p>
			<h2 class="chapter-title">
				Right next to the crowd on average, <em>miles apart on the extremes.</em>
			</h2>
		</div>

		<CrowdDivergence />
	</section>

	<!-- 05 · Favorite Genres -->
	<section id="genres" class="chapter" {@attach reveal}>
		<div class="chapter-head">
			<p class="chapter-kicker">05 · Favorite Genres</p>
			<h2 class="chapter-title">
				You almost always love a documentary. <em>Horror? You still keep coming back.</em>
			</h2>
		</div>

		<MoodSpectrum />
	</section>

	<!-- 06 · Full List -->
	<section id="list" class="chapter" {@attach reveal}>
		<div class="chapter-head">
			<p class="chapter-kicker">06 · Everything You Watched</p>
			<h2 class="chapter-title">All {jpmdb.meta.total_watches.toLocaleString()} watches.</h2>
		</div>

		<WatchLedger />
	</section>
</main>

<footer class="colophon container mono">
	<span>jpmdb · 2016–{jpmdb.meta.latest_year}</span>
	<span>{jpmdb.meta.total_watches.toLocaleString()} watches · updated for 2027</span>
</footer>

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
		padding-block: 1.25rem;
		border-bottom: 1px solid var(--rule);
	}

	.masthead-left {
		display: flex;
		align-items: baseline;
		gap: 0.85rem;
	}

	.brand {
		font-size: 1.45rem;
		font-weight: 500;
		letter-spacing: -0.02em;
		text-decoration: none;
	}

	.masthead-span {
		font-size: 0.72rem;
		color: var(--ink-muted);
		letter-spacing: 0.06em;
	}

	.masthead-nav {
		display: flex;
		flex-wrap: wrap;
		gap: 0.35rem 1.25rem;
		font-size: 0.72rem;
		color: var(--ink-muted);
	}

	.masthead-nav a {
		text-decoration: none;
	}

	.masthead-nav a:hover {
		color: var(--vermilion);
	}

	.theme-btn {
		font-size: 0.72rem;
		letter-spacing: 0.08em;
		text-transform: uppercase;
		color: var(--ink-muted);
		padding: 0.25rem 0;
		border-bottom: 1px solid var(--rule-strong);
		transition: color 150ms ease, border-color 150ms ease;
	}

	.theme-btn:hover {
		color: var(--vermilion);
		border-bottom-color: var(--vermilion);
	}

	/* Wrapped Hero */
	.hero {
		padding-block: clamp(2.75rem, 6vw, 4.75rem) clamp(2.25rem, 4.5vw, 3.5rem);
	}

	.hero-title {
		font-weight: 400;
		font-size: clamp(2.6rem, 6.2vw, 4.6rem);
		line-height: 1.02;
		letter-spacing: -0.03em;
		margin: 0;
	}

	.hero-title em {
		font-style: italic;
		color: var(--vermilion);
	}

	.hero-lead {
		font-size: clamp(1.05rem, 1.55vw, 1.25rem);
		color: var(--ink-muted);
		margin: 1rem 0 0;
		max-width: 52ch;
	}

	.hero-lead strong {
		color: var(--ink);
		font-weight: 500;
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

	@media (max-width: 980px) {
		.top5-grid {
			grid-template-columns: repeat(2, minmax(0, 1fr));
		}
	}

	@media (max-width: 520px) {
		.top5-grid {
			grid-template-columns: 1fr;
		}
	}

	.top5-card {
		height: 100%;
		display: flex;
		flex-direction: column;
		gap: 0.45rem;
		padding: 0.95rem 1rem;
		background: var(--paper-deep);
		border: 1px solid var(--rule);
		border-top: 2px solid var(--vermilion);
		text-decoration: none;
		transition: border-color 160ms ease, transform 160ms ease;
	}

	.top5-card:hover {
		border-color: var(--vermilion);
		transform: translateY(-2px);
	}

	.top5-rank {
		font-size: 0.68rem;
		color: var(--ink-faint);
	}

	.top5-title {
		font-size: 1.05rem;
		line-height: 1.24;
		color: var(--ink);
	}

	.top5-meta {
		margin-top: auto;
		padding-top: 0.45rem;
		display: flex;
		justify-content: space-between;
		align-items: baseline;
		font-size: 0.74rem;
		color: var(--ink-muted);
	}

	.top5-score {
		font-size: 0.92rem;
		color: var(--vermilion);
	}

	.colophon {
		display: flex;
		flex-wrap: wrap;
		justify-content: space-between;
		gap: 0.5rem 2rem;
		padding-block: 2rem 3rem;
		border-top: 1px solid var(--rule-strong);
		font-size: 0.72rem;
		color: var(--ink-muted);
	}

	@media (max-width: 860px) {
		.masthead-nav {
			display: none;
		}
	}
</style>
