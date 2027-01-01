<script lang="ts">
	import { onMount } from 'svelte';

	const CEREMONY = Date.parse('2027-01-30T13:30:00-05:00'); // 1:30 PM Eastern

	// Whole seconds left. Unknown until the page is live, since the site is prebuilt.
	let left = $state<number | null>(null);
	onMount(() => {
		const tick = () => (left = Math.ceil((CEREMONY - Date.now()) / 1000));
		tick();
		const timer = setInterval(tick, 250);
		return () => clearInterval(timer);
	});

	const s = $derived(Math.max(0, left ?? 0));
	const days = $derived(Math.floor(s / 86400));
	const units = $derived([
		{ n: Math.floor(s / 3600) % 24, label: 'hour' },
		{ n: Math.floor(s / 60) % 60, label: 'minute' },
		{ n: s % 60, label: 'second' }
	]);
	const plural = (n: number, label: string) => (n === 1 ? label : `${label}s`);

	// The hand sweeps once a minute, like the countdown at the start of an old film reel
	const sweep = $derived.by(() => {
		const a = (((60 - (s % 60)) % 60) / 60) * Math.PI * 2;
		const px = 150 + 200 * Math.sin(a);
		const py = 100 - 200 * Math.cos(a);
		return `M150 100V-100A200 200 0 ${a > Math.PI ? 1 : 0} 1 ${px.toFixed(1)} ${py.toFixed(1)}Z`;
	});
</script>

<section aria-label="Countdown to the big day">
	{#if left !== null && left <= 0}
		<h3 class="display">{left > -43200 ? 'Today’s the day!' : 'Married January 30, 2027'}</h3>
	{:else}
		<h3 class="display">Countdown to the big day</h3>
		<div class={['timer', left === null && 'waiting']} role="timer">
			<svg viewBox="0 0 300 200" role="img" aria-label="{days} {plural(days, 'day')}">
				<clipPath id="leader"><rect width="300" height="200" rx="10" /></clipPath>
				<g clip-path="url(#leader)">
					<rect width="300" height="200" fill="var(--corn)" />
					<path d={sweep} fill="var(--butter)" />
					<path d="M0 100H300M150 0V200" stroke="var(--grape)" stroke-width="2" />
					<circle cx="150" cy="100" r="88" fill="none" stroke="var(--grape)" stroke-width="3" />
					<circle cx="150" cy="100" r="76" fill="var(--corn)" stroke="var(--grape)" stroke-width="3" />
				</g>
				<text class="days" x="150" y="118" text-anchor="middle">{days}</text>
				<text class="unit" x="150" y="147" text-anchor="middle">{plural(days, 'day')}</text>
			</svg>
			<div class="units">
				{#each units as u}
					<div><b class="display">{String(u.n).padStart(2, '0')}</b><span>{plural(u.n, u.label)}</span></div>
				{/each}
			</div>
		</div>
	{/if}
</section>

<style>
	section {
		margin-top: 2.5rem;
		padding-bottom: 0.5rem;
	}
	h3 {
		font-size: min(7.1vw, 2.6rem); /* one line on any phone */
		white-space: nowrap;
		font-weight: 400;
		line-height: 1.05;
	}
	.timer {
		margin-top: 1.25rem;
	}
	.waiting {
		visibility: hidden;
	}
	svg {
		display: block;
		width: 100%;
	}
	.days,
	.unit {
		fill: var(--grape);
	}
	.days {
		font-family: var(--display);
		font-size: 76px;
	}
	.unit {
		font-size: 19px;
		font-weight: 700;
	}
	.units {
		display: grid;
		grid-template-columns: repeat(3, 1fr);
		gap: 0.5rem;
		margin-top: 0.5rem;
	}
	.units div {
		display: grid;
		justify-items: center;
		padding: 0.7rem 0 0.6rem;
		border-radius: 10px;
		background: var(--grape);
		color: var(--corn);
	}
	b {
		font-weight: 400;
		font-size: 2.3rem;
		line-height: 1;
	}
	.units span {
		margin-top: 0.25rem;
		font-size: 0.92rem;
	}
</style>
