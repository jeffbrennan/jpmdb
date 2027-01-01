<script lang="ts">
	import type { Snippet } from 'svelte';
	import type { Attachment } from 'svelte/attachments';

	let {
		title,
		icon,
		onclose,
		children
	}: { title: string; icon: Snippet; onclose: () => void; children: Snippet } = $props();

	const id = $props.id();

	const open: Attachment<HTMLDialogElement> = (node) => {
		node.showModal();
		const root = document.documentElement;
		// Sheets can stack, so closing the top one keeps the page locked for the one below.
		const before = root.style.overflow;
		root.style.overflow = 'hidden';
		return () => {
			root.style.overflow = before;
		};
	};
</script>

<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
<dialog
	class="tone-white"
	aria-labelledby={id}
	{@attach open}
	{onclose}
	onclick={(e) => e.target === e.currentTarget && e.currentTarget.close()}
>
	<div class="sheet is-visible">
		<header>
			<span class="icon">{@render icon()}</span>
			<h2 {id} class={[title.length > 22 && 'long']}>{title}</h2>
			<button aria-label="Close" onclick={(e) => e.currentTarget.closest('dialog')?.close()}>
				<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 5l14 14M19 5L5 19" /></svg>
			</button>
		</header>
		{@render children()}
	</div>
</dialog>

<style>
	dialog {
		width: min(34rem, 100vw);
		max-width: none;
		max-height: 88dvh;
		margin: auto auto 0;
		padding: 0;
		border: 0;
		border-radius: 24px 24px 0 0;
		overflow-y: auto;
		overscroll-behavior: contain;
		animation: rise 380ms var(--ease);
	}
	dialog::backdrop {
		background: rgb(18 7 34 / 0.65);
	}
	@keyframes rise {
		from {
			transform: translateY(40%);
			opacity: 0;
		}
	}
	@media (min-width: 700px) {
		dialog {
			margin: auto;
			border-radius: 24px;
		}
	}
	.sheet {
		--line: var(--blue);
		--now: var(--hot);
		padding: 0 1.25rem calc(1.5rem + env(safe-area-inset-bottom));
	}
	header {
		position: sticky;
		top: 0;
		z-index: 1;
		display: flex;
		align-items: center;
		gap: 0.7rem;
		margin-inline: -1.25rem;
		padding: 1.1rem 1.25rem 0.8rem;
		background: var(--field);
	}
	header .icon {
		flex: none;
	}
	.icon :global(svg) {
		display: block;
		width: 2rem;
		fill: var(--ink);
	}
	h2 {
		flex: 1;
		font-size: 2.1rem;
		line-height: 1;
		overflow-wrap: anywhere;
	}
	h2.long {
		font-size: 1.5rem;
		line-height: 1.1;
	}
	button {
		flex: none;
		display: grid;
		place-items: center;
		width: 2.75rem;
		height: 2.75rem;
		margin-right: -0.5rem;
	}
	button svg {
		width: 1.4rem;
		fill: none;
		stroke: var(--ink);
		stroke-width: 3;
		stroke-linecap: round;
	}
	/* Shared by everything shown in a sheet */
	.sheet :global {
		.stats {
			display: grid;
			grid-template-columns: repeat(3, 1fr);
			gap: 0.75rem;
			margin: 0.5rem 0 0;
		}
		.stats dt {
			font-weight: 700;
			font-size: 0.95rem;
		}
		.stats dd {
			margin: 0;
			font-size: 2.2rem;
			line-height: 1.1;
		}
		.stats .note {
			font-size: 0.88rem;
			color: var(--ink-muted);
		}
		h3 {
			margin: 1.75rem 0 0.5rem;
			font-size: 1.1rem;
		}
	}
</style>
