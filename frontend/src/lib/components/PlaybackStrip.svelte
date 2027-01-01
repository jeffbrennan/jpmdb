<script lang="ts">
	import { onMount } from 'svelte';

	let progress = $state(0);
	/** Where each section starts and ends, as a share of the page. */
	let chapters = $state<{ from: number; to: number }[]>([]);
	let scrubbing = $state(false);
	let track: HTMLDivElement;

	const maxScroll = () => document.documentElement.scrollHeight - innerHeight;
	const clamp = (n: number) => Math.min(1, Math.max(0, n));

	onMount(() => {
		const main = document.querySelector('main')!;
		const onScroll = () => {
			const max = maxScroll();
			progress = max > 0 ? clamp(scrollY / max) : 0;
		};
		const measure = () => {
			const total = main.offsetHeight;
			chapters = [...main.querySelectorAll<HTMLElement>(':scope > section')].map((s) => ({
				from: s.offsetTop / total,
				to: (s.offsetTop + s.offsetHeight) / total
			}));
			onScroll();
		};
		const sizes = new ResizeObserver(measure);
		sizes.observe(main);
		addEventListener('scroll', onScroll, { passive: true });
		return () => {
			sizes.disconnect();
			removeEventListener('scroll', onScroll);
		};
	});

	function scrub(e: PointerEvent) {
		const box = track.getBoundingClientRect();
		scrollTo({ top: clamp((e.clientX - box.left) / box.width) * maxScroll(), behavior: 'instant' });
	}
</script>

<!-- Decorative shortcut for normal scrolling, so it stays out of the accessibility tree -->
<div
	class={['strip', scrubbing && 'scrubbing']}
	aria-hidden="true"
	onpointerdown={(e) => {
		e.currentTarget.setPointerCapture(e.pointerId);
		scrubbing = true;
		scrub(e);
	}}
	onpointermove={(e) => scrubbing && scrub(e)}
	onpointerup={() => (scrubbing = false)}
	onpointercancel={() => (scrubbing = false)}
>
	<div class="track" bind:this={track}>
		{#each chapters as c}
			<div class="chapter" style:flex-grow={c.to - c.from}>
				<div style:transform="scaleX({clamp((progress - c.from) / (c.to - c.from))})"></div>
			</div>
		{/each}
		<i style:left="{progress * 100}%"></i>
	</div>
</div>

<style>
	.strip {
		position: fixed;
		z-index: 20;
		inset: auto 0 0;
		padding: 0 1.1rem env(safe-area-inset-bottom);
		background: #120722;
		cursor: pointer;
		touch-action: none;
		user-select: none;
		-webkit-user-select: none;
	}
	.track {
		position: relative;
		display: flex;
		align-items: center;
		gap: 3px;
		height: 28px;
	}
	.chapter {
		flex-basis: 0;
		height: 4px;
		background: #6a5f80;
		overflow: hidden;
		transition: height 150ms ease;
	}
	.chapter div {
		height: 100%;
		background: var(--pink);
		transform-origin: left;
	}
	i {
		position: absolute;
		top: 50%;
		width: 14px;
		height: 14px;
		margin: -7px;
		border-radius: 50%;
		background: var(--pink);
		transition: transform 150ms ease;
	}
	.scrubbing .chapter {
		height: 7px;
	}
	.scrubbing i {
		transform: scale(1.4);
	}
</style>
