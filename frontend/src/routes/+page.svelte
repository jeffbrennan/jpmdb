<script lang="ts">
	import { onMount } from 'svelte';
	import { reveal } from '$lib/actions/reveal';
	import BarometerTimeline from '$lib/components/BarometerTimeline.svelte';
	import CrowdDivergence from '$lib/components/CrowdDivergence.svelte';
	import MediumSplit from '$lib/components/MediumSplit.svelte';
	import MoodSpectrum from '$lib/components/MoodSpectrum.svelte';
	import NostalgiaBarometer from '$lib/components/NostalgiaBarometer.svelte';
	import WatchLedger from '$lib/components/WatchLedger.svelte';
	import { fmtRating, jpmdb } from '$lib/data';

	let darkMode = $state(false);
	let scrollProgress = $state(0);

	onMount(() => {
		darkMode = document.documentElement.dataset.theme === 'dark';

		const onScroll = () => {
			const max = document.documentElement.scrollHeight - window.innerHeight;
			scrollProgress = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
		};
		onScroll();
		window.addEventListener('scroll', onScroll, { passive: true });
		return () => window.removeEventListener('scroll', onScroll);
	});

	function toggleTheme() {
		darkMode = !darkMode;
		const next = darkMode ? 'dark' : 'light';
		if (darkMode) {
			document.documentElement.dataset.theme = 'dark';
		} else {
			delete document.documentElement.dataset.theme;
		}
		try {
			localStorage.setItem('jpmdb-theme', next);
		} catch {}
	}

	const y2026 = jpmdb.yearly[jpmdb.yearly.length - 1];
</script>

<!-- Quiet reading progress barometer hairline -->
<div class="progress-rail" aria-hidden="true">
	<div class="progress-fill" style:transform="scaleX({scrollProgress})"></div>
</div>

<header class="masthead container">
	<div class="masthead-left">
		<a href="#top" class="brand serif">jpmdb</a>
		<span class="mono masthead-span">2016 — {jpmdb.meta.latest_year}</span>
	</div>

	<nav class="masthead-nav mono" aria-label="Plates">
		<a href="#barometer">I. Barometer</a>
		<a href="#medium">II. Medium</a>
		<a href="#nostalgia">III. Nostalgia</a>
		<a href="#crowd">IV. Crowd</a>
		<a href="#spectrum">V. Mood</a>
		<a href="#ledger">Index</a>
	</nav>

	<button
		class="theme-btn mono"
		onclick={toggleTheme}
		aria-label={darkMode ? 'Switch to archival paper mode' : 'Switch to darkroom mode'}
	>
		{darkMode ? 'Paper' : 'Darkroom'}
	</button>
</header>

<main id="top" class="container">
	<!-- Opening Monograph Header + Plate I immediately visible -->
	<section id="barometer" class="opening plate is-visible">
		<div class="opening-grid">
			<div>
				<p class="plate-numeral">Plate I · Chronological Barometer</p>
				<h1 class="opening-title serif">
					Eleven years of cinema, read as an <em>emotional barometer.</em>
				</h1>
			</div>
			<p class="plate-lead">
				Across <strong>{jpmdb.meta.total_watches.toLocaleString()}</strong> films, seasons, and
				shorts logged in watch order, Juan’s baseline drifts gently downward from a warm
				<strong>7.69</strong> in 2017 to a record low of <strong>{fmtRating(y2026.mean, 2)}</strong>
				across <strong>{y2026.count}</strong> entries in 2026.
			</p>
		</div>

		<BarometerTimeline />
	</section>

	<!-- Plate II: Film vs TV -->
	<section id="medium" class="plate" {@attach reveal}>
		<div class="plate-head">
			<div>
				<p class="plate-numeral">Plate II · Film vs. Television</p>
				<h2 class="plate-title">
					Television retreated, yet <em>never lost its edge.</em>
				</h2>
			</div>
			<p class="plate-lead">
				Series shrank from nearly a third of Juan’s log in 2018 to just
				<strong>{Math.round((y2026.tv_count / y2026.count) * 100)}%</strong> in 2026. Still, TV
				outscored film in every single year on record—averaging
				<strong>{fmtRating(jpmdb.meta.tv_mean, 2)}</strong> against film’s
				<strong>{fmtRating(jpmdb.meta.film_mean, 2)}</strong>.
			</p>
		</div>

		<MediumSplit />
	</section>

	<!-- Plate III: New vs Nostalgia -->
	<section id="nostalgia" class="plate" {@attach reveal}>
		<div class="plate-head">
			<div>
				<p class="plate-numeral">Plate III · New vs. Nostalgia</p>
				<h2 class="plate-title">
					The <em>2026 inversion</em> toward older cinema.
				</h2>
			</div>
			<p class="plate-lead">
				For most of the decade, current releases outperformed older catalog picks. In 2026,
				films sixteen or more years old reached an all-time high share
				(<strong>{Math.round(y2026.nostalgia_share * 100)}%</strong>) and beat new releases by
				<strong>+0.79</strong>—<strong>{fmtRating(y2026.nostalgia_mean, 2)}</strong> to
				<strong>{fmtRating(y2026.new_mean, 2)}</strong>.
			</p>
		</div>

		<NostalgiaBarometer />
	</section>

	<!-- Plate IV: Against the Crowd -->
	<section id="crowd" class="plate" {@attach reveal}>
		<div class="plate-head">
			<div>
				<p class="plate-numeral">Plate IV · Against the Crowd</p>
				<h2 class="plate-title">
					Close to IMDb on average, <em>unforgiving at the margins.</em>
				</h2>
			</div>
			<p class="plate-lead">
				Across all matched titles Juan sits within <strong>+0.08</strong> of IMDb’s consensus,
				yet his rejections plunge up to six points below the crowd—while eccentric 2026 favorites
				like <em>Teenage Sex and Death at Camp Miasma</em> soar more than three points above it.
			</p>
		</div>

		<CrowdDivergence />
	</section>

	<!-- Plate V: Mood Spectrum -->
	<section id="spectrum" class="plate" {@attach reveal}>
		<div class="plate-head">
			<div>
				<p class="plate-numeral">Plate V · Genre &amp; Annual Shape</p>
				<h2 class="plate-title">
					Nonfiction stays warm; <em>horror keeps him coming back anyway.</em>
				</h2>
			</div>
			<p class="plate-lead">
				Documentaries hold the highest mean (<strong>7.89</strong>) and tightest spread. Horror
				sits near the floor (<strong>6.43</strong> across 342 entries), widening every autumn’s
				distribution tail.
			</p>
		</div>

		<MoodSpectrum />
	</section>

	<!-- Index: Complete Ledger -->
	<section id="ledger" class="plate" {@attach reveal}>
		<div class="plate-head">
			<div>
				<p class="plate-numeral">Index · Complete Archive</p>
				<h2 class="plate-title">Every watch, 2016–2026.</h2>
			</div>
			<p class="plate-lead">
				Filter by year, medium, or release era; click any title to open its IMDb record.
			</p>
		</div>

		<WatchLedger />
	</section>
</main>

<footer class="colophon container mono">
	<span>jpmdb · Juan’s movie &amp; television ledger, 2016–{jpmdb.meta.latest_year}</span>
	<span>{jpmdb.meta.total_watches.toLocaleString()} entries · Polars · DuckDB · SvelteKit</span>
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
		padding-block: 1.35rem;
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
		gap: 0.35rem 1.35rem;
		font-size: 0.74rem;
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

	.opening {
		border-top: none;
		padding-top: clamp(2rem, 4.5vw, 3.5rem);
	}

	.opening-grid {
		display: grid;
		grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
		gap: 1.25rem 3rem;
		align-items: end;
		margin-bottom: clamp(1.5rem, 3vw, 2.25rem);
	}

	.opening-title {
		font-weight: 400;
		font-size: clamp(2.15rem, 4.6vw, 3.45rem);
		line-height: 1.04;
		letter-spacing: -0.028em;
		margin: 0;
	}

	.opening-title em {
		font-style: italic;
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
		.opening-grid {
			grid-template-columns: 1fr;
			gap: 0.9rem;
		}
	}
</style>
