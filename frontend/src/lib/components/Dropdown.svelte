<script lang="ts">
	import { tick } from 'svelte';

	interface Option {
		value: string;
		label: string;
		/** Extra detail, shown in the open menu only */
		note?: string;
	}

	let {
		label,
		options,
		value,
		onchange
	}: {
		label: string;
		options: Option[];
		value: string;
		onchange: (value: string) => void;
	} = $props();

	const id = $props.id();
	const STRIP = 44; // room for the playback strip along the bottom

	let root: HTMLDivElement;
	let trigger: HTMLButtonElement;
	let menu = $state<HTMLUListElement>();
	let open = $state(false);
	let up = $state(false);
	let right = $state(false);
	let maxHeight = $state(400);

	const current = $derived(options.find((o) => o.value === value) ?? options[0]);
	const items = () => [...(menu?.querySelectorAll('button') ?? [])];

	async function show() {
		open = true;
		await tick();
		if (!menu) return;
		// Open toward whichever side has room
		const box = trigger.getBoundingClientRect();
		const below = window.innerHeight - STRIP - box.bottom - 12;
		const above = box.top - 12;
		up = menu.scrollHeight > below && above > below;
		maxHeight = Math.max(140, Math.min(420, up ? above : below));
		right = box.left + menu.offsetWidth > document.documentElement.clientWidth - 8;
		await tick();
		items()[options.indexOf(current)]?.focus({ preventScroll: true });
		const on = menu.querySelector<HTMLElement>('[aria-selected="true"]');
		if (on) menu.scrollTop = on.offsetTop - menu.clientHeight / 2;
	}

	function close(refocus = true) {
		open = false;
		if (refocus) trigger.focus({ preventScroll: true });
	}

	function onkeydown(e: KeyboardEvent) {
		if (!open) {
			if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
				e.preventDefault();
				show();
			}
			return;
		}
		const all = items();
		const at = all.indexOf(document.activeElement as HTMLButtonElement);
		const to = {
			ArrowDown: Math.min(all.length - 1, at + 1),
			ArrowUp: Math.max(0, at - 1),
			Home: 0,
			End: all.length - 1
		}[e.key];
		if (to !== undefined) {
			e.preventDefault();
			all[to].focus();
		} else if (e.key === 'Escape') {
			close();
		} else if (e.key === 'Tab') {
			close(false);
		}
	}
</script>

<svelte:window onpointerdown={(e) => open && !root.contains(e.target as Node) && close(false)} />

<!-- svelte-ignore a11y_no_static_element_interactions -->
<div class="dropdown" bind:this={root} {onkeydown}>
	<button
		type="button"
		class="trigger"
		bind:this={trigger}
		aria-label="{label}: {current.label}"
		aria-haspopup="listbox"
		aria-expanded={open}
		aria-controls={id}
		onclick={() => (open ? close() : show())}
	>
		<span>{current.label}</span>
		<svg viewBox="0 0 12 8" aria-hidden="true"><path d="M1.500 1.500L6 6l4.500-4.500" /></svg>
	</button>
	{#if open}
		<ul
			{id}
			role="listbox"
			aria-label={label}
			class={['tone-white', up && 'up', right && 'right']}
			style:max-height="{maxHeight}px"
			bind:this={menu}
		>
			{#each options as o (o.value)}
				<li role="presentation">
					<button
						type="button"
						role="option"
						tabindex="-1"
						aria-selected={o.value === value}
						onclick={() => {
							onchange(o.value);
							close();
						}}
					>
						{o.label}{#if o.note}<small>{o.note}</small>{/if}
					</button>
				</li>
			{/each}
		</ul>
	{/if}
</div>

<style>
	.dropdown {
		position: relative;
	}
	.trigger {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 0.4rem;
		width: 100%;
		min-height: 2.5rem;
		padding: 0.3rem clamp(0.55rem, 3.4vw, 0.8rem);
		border: 2px solid currentColor;
		border-radius: 99px;
		font-size: clamp(0.88rem, 4.1vw, 0.95rem);
		font-weight: 700;
		white-space: nowrap;
	}
	.trigger svg {
		flex: none;
		width: 0.7rem;
		fill: none;
		stroke: currentColor;
		stroke-width: 2.5;
		stroke-linecap: round;
		stroke-linejoin: round;
		transition: transform 200ms var(--ease);
	}
	.trigger[aria-expanded='true'] svg {
		transform: rotate(180deg);
	}
	ul {
		position: absolute;
		z-index: 10;
		top: calc(100% + 6px);
		left: 0;
		min-width: max(100%, 9rem);
		padding: 0.35rem;
		border: 2px solid var(--grape);
		border-radius: 18px;
		overflow-y: auto;
		overscroll-behavior: contain;
		transform-origin: top;
		animation: pop 180ms var(--ease);
	}
	ul.up {
		top: auto;
		bottom: calc(100% + 6px);
		transform-origin: bottom;
	}
	ul.right {
		left: auto;
		right: 0;
	}
	@keyframes pop {
		from {
			opacity: 0;
			transform: scaleY(0.85);
		}
	}
	li button {
		display: flex;
		align-items: baseline;
		justify-content: space-between;
		gap: 1.5rem;
		width: 100%;
		min-height: 2.5rem;
		padding: 0.5rem 0.8rem;
		border-radius: 12px;
		white-space: nowrap;
		text-align: left;
	}
	li button:focus-visible {
		outline-offset: -3px;
	}
	@media (hover: hover) {
		li button:hover {
			background: var(--lilac);
		}
	}
	li button[aria-selected='true'] {
		background: var(--butter);
		font-weight: 700;
	}
	small {
		font-size: 0.85rem;
		font-weight: 400;
		color: var(--ink-muted);
	}
</style>
