import type { Title } from '$lib/types';

/** The title whose details are open. Anything on the page can set it; +page.svelte shows it. */
class Detail {
	entry = $state.raw<Title | null>(null);
}

export const detail = new Detail();
