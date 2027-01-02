<script lang="ts">
	let { title }: { title: string } = $props();

	const stripes = [0, 1, 2, 3, 4, 5];
</script>

<svg viewBox="0 -18 350 196" role="img" aria-label={title}>
	<defs>
		<clipPath id="stick"><rect x="6" y="0" width="338" height="30" rx="5" /></clipPath>
	</defs>

	<rect x="6" y="50" width="338" height="124" rx="10" fill="var(--grape)" />
	<g transform="translate(0,50)" clip-path="url(#stick)">
		<rect x="6" width="338" height="30" fill="var(--grape)" />
		{#each stripes as s}<path d="M{s * 64 - 8} 0h32l22 30h-32Z" fill="var(--corn)" />{/each}
	</g>
	<path d="M6 80H344" stroke="var(--grape)" stroke-width="3" />
	<text x="175" y="145" text-anchor="middle">{title}</text>

	<g class="arm">
		<g transform="translate(0,20)" clip-path="url(#stick)">
			<rect x="6" width="338" height="30" fill="var(--grape)" />
			{#each stripes as s}<path d="M{s * 64 + 14} 0h32l-22 30h-32Z" fill="var(--corn)" />{/each}
		</g>
	</g>
	<circle cx="20" cy="50" r="7" fill="var(--butter)" stroke="var(--grape)" stroke-width="3" />
</svg>

<style>
	svg {
		width: 100%;
		overflow: visible;
	}
	text {
		font-family: var(--display);
		font-size: 46px;
		letter-spacing: -0.015em;
		fill: var(--corn);
	}
	/* Opens wide, snaps shut, settles slightly open */
	.arm {
		transform-origin: 20px 50px;
		transform: rotate(-6deg);
		animation: clap 1300ms 250ms both;
	}
	@keyframes clap {
		0% {
			transform: rotate(-6deg);
			animation-timing-function: ease-out;
		}
		40% {
			transform: rotate(-13deg);
			animation-timing-function: cubic-bezier(0.7, 0, 1, 0.6);
		}
		54% {
			transform: rotate(0);
			animation-timing-function: ease-out;
		}
		64% {
			transform: rotate(-2.5deg);
			animation-timing-function: ease-in;
		}
		74% {
			transform: rotate(0);
			animation-timing-function: ease-in-out;
		}
		100% {
			transform: rotate(-6deg);
		}
	}
</style>
