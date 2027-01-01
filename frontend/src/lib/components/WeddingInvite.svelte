<script lang="ts">
	import Countdown from '$lib/components/Countdown.svelte';
	import Kernel from '$lib/components/Kernel.svelte';
	import { fmtRating, jpmdb, weddingPicks } from '$lib/data';
	import { detail } from '$lib/detail.svelte';
	import { jitter } from '$lib/stats';

	// Happy couples only: every couple ends up together and every wedding happens. None of these appear anywhere in the 2016–2026 log. Ids must also be in wedding_picks.json. `like` is a title that does.
	const picks = [
		{ rhyme: 'Something old', id: 'tt0025878', why: 'A happily married couple solves a murder and drinks a lot of martinis.', like: 'Black Bag' },
		{ rhyme: 'Something new', id: 'tt2194499', why: 'Domhnall Gleeson finds out he can time travel and uses it to meet his wife.', like: 'Brooklyn' },
		{ rhyme: 'Something borrowed', id: 'tt0115685', why: 'Two dads host their son’s future in-laws. Mike Nichols also directed Carnal Knowledge.', like: 'Carnal Knowledge' },
		{ rhyme: 'Something blue', id: 'tt0259446', why: 'A couple wins over her huge Greek family, whose cure for everything is Windex.', like: 'The Big Sick' },
		{ rhyme: 'And a sixpence in your shoe', id: 'tt0101862', why: 'Steve Martin owns a shoe company and can’t believe what a wedding costs.', like: 'Planes, Trains & Automobiles' }
	].map((p) => ({
		...p,
		movie: weddingPicks.find((m) => m.tconst === p.id)!,
		liked: jpmdb.entries.find((e) => e.title === p.like)
	}));

	const confetti = Array.from({ length: 44 }, (_, i) => ({
		dx: (jitter(i) - 0.5) * 460,
		up: -130 - jitter(i + 40) * 240,
		delay: 350 + jitter(i + 80) * 350,
		turn: jitter(i + 120) * 360
	}));

	let open = $state(false);
</script>

<div class={['wrap', open && 'open']}>
	<button class="envelope" onclick={() => (open = !open)} aria-expanded={open} aria-controls="picks">
		<svg viewBox="0 55 350 235" aria-hidden="true">
			<rect x="15" y="70" width="320" height="215" rx="10" fill="var(--hot)" />
			<path class="flap behind" d="M15 78Q15 70 25 70H325Q335 70 335 78L185 192Q175 199 165 192Z" fill="#a01049" />
			<g class="card">
				<rect x="38" y="84" width="274" height="146" rx="6" fill="var(--corn)" />
				<!-- Two rings -->
				<g transform="translate(0,12)" fill="none" stroke="var(--butter)" stroke-width="9"><circle cx="157" cy="140" r="27" /><circle cx="193" cy="140" r="27" /></g>
				<path transform="translate(0,20)" d="M193 100l9-11h-18ZM184 89h18l-4-7h-10Z" fill="var(--blue)" />
			</g>
			<path class="flap front" d="M15 78Q15 70 25 70H325Q335 70 335 78L185 192Q175 199 165 192Z" fill="#a01049" />
			<path d="M15 76L150 184Q175 203 200 184L335 76V275Q335 285 325 285H25Q15 285 15 275Z" fill="#d93a7c" />
			<path d="M20 281L140 179M330 281L210 179" stroke="#a01049" stroke-width="2.5" />
			<g class="seal" transform="translate(175,190)"><circle r="30" fill="var(--butter)" /><path d="M0 15C-26-2-13-19 0-7 13-19 26-2 0 15Z" fill="var(--hot)" /></g>
			{#if open}
				<g transform="translate(175,130)">
					{#each confetti as c}
						<g class="bit" style:--dx="{c.dx.toFixed(0)}px" style:--up="{c.up.toFixed(0)}px" style:animation-delay="{c.delay.toFixed(0)}ms">
							<Kernel kind={c.turn > 150 ? 'golden' : 'popped'} turn={c.turn} size={0.9} />
						</g>
					{/each}
				</g>
			{/if}
		</svg>
		<span>{open ? 'Close' : 'Open'}</span>
	</button>

	<div id="picks" class="picks" inert={!open}>
		<div>
			<p class="display toast">Congratulations!</p>
			<p>Here are some movies about happy couples that aren’t on your list yet.</p>
			<ol>
				{#each picks as p, i}
					<li style:transition-delay="{700 + i * 110}ms">
						<h3>{p.rhyme}</h3>
						<button class="display" onclick={() => (detail.entry = p.movie)}>{p.movie.title}</button> <span>{p.movie.start_year}</span>
						<p>
							{p.why}
							{#if p.liked}You gave {p.why.includes(p.liked.title) ? 'that' : p.liked.title} a {fmtRating(p.liked.rating)}.{/if}
						</p>
					</li>
				{/each}
			</ol>
			<Countdown />
		</div>
	</div>
</div>

<style>
	.envelope {
		/* Popcorn flies over the scalloped section edge, which sits at 1 */
		position: relative;
		z-index: 2;
		padding-top: 5.5rem;
		display: block;
		width: 100%;
		max-width: 30rem;
		margin-inline: auto;
		text-align: center;
	}
	svg {
		width: 100%;
		overflow: visible;
		animation: nudge 5s ease-in-out infinite;
	}
	.open svg {
		animation: none;
	}
	@keyframes nudge {
		0%, 80%, 100% { transform: none; }
		84% { transform: rotate(-2.500deg); }
		88% { transform: rotate(2.500deg); }
		92% { transform: rotate(-1.500deg); }
	}
	.envelope span {
		display: inline-block;
		margin-top: 1.2rem;
		background: var(--grape);
		color: var(--corn);
		font-weight: 700;
		padding: 0.75rem 1.5rem;
		border-radius: 99px;
	}
	.flap {
		transform-origin: 175px 72px;
		transition: transform 500ms ease-in-out;
	}
	.open .flap {
		transform: scaleY(-0.75);
	}
	.seal circle,
	.seal path {
		transition: transform 300ms, opacity 300ms;
	}
	.open .seal > * {
		transform: scale(1.6);
		opacity: 0;
	}
	.behind {
		visibility: hidden;
	}
	.open .behind {
		visibility: visible;
		transition: transform 500ms ease-in-out, visibility 0s 250ms;
	}
	.open .front {
		visibility: hidden;
		transition: transform 500ms ease-in-out, visibility 0s 250ms;
	}
	.card {
		transform: translateY(50px);
		transition: transform 800ms var(--spring);
	}
	.open .card {
		transform: translateY(-62px);
		transition-delay: 350ms;
	}
	.bit {
		animation: burst 2200ms cubic-bezier(0.15, 0.7, 0.4, 1) both;
	}
	@keyframes burst {
		0% { transform: none; opacity: 0; }
		8% { opacity: 1; }
		45% { transform: translate(calc(var(--dx) * 0.7), var(--up)) rotate(200deg); animation-timing-function: ease-in; }
		80% { opacity: 1; }
		100% { transform: translate(var(--dx), 260px) rotate(480deg); opacity: 0; }
	}
	.picks {
		display: grid;
		grid-template-rows: 0fr;
		visibility: hidden;
		transition: grid-template-rows 800ms 500ms var(--ease), visibility 0s 1300ms;
	}
	.open .picks {
		grid-template-rows: 1fr;
		visibility: visible;
		transition-delay: 500ms, 0s;
	}
	.picks > div {
		overflow: hidden;
		max-width: 34rem;
		margin-inline: auto;
	}
	.toast {
		font-size: clamp(2.2rem, 10vw, 3.4rem);
		line-height: 1;
		margin-block: 2.5rem 0.7rem;
	}
	li {
		padding-block: 1.1rem;
		border-bottom: 2px solid var(--rule);
		opacity: 0;
		transform: translateY(20px);
		transition: opacity 400ms, transform 600ms var(--ease);
	}
	li:last-child {
		border: 0;
	}
	.open li {
		opacity: 1;
		transform: none;
	}
	h3 {
		font-size: 1rem;
		color: #8f0f43;
	}
	li button {
		font-size: 1.65rem;
		line-height: 1.1;
		text-align: left;
	}
	li p {
		margin-top: 0.25rem;
	}
</style>
