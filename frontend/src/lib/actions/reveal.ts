import type { Attachment } from 'svelte/attachments';

/** Adds `is-visible` once, when the node is properly on screen. */
export const reveal: Attachment<HTMLElement> = (node) => {
	if (typeof IntersectionObserver === 'undefined') {
		node.classList.add('is-visible');
		return;
	}

	const observer = new IntersectionObserver(
		([entry]) => {
			if (!entry.isIntersecting) return;
			node.classList.add('is-visible');
			observer.disconnect();
		},
		{ threshold: 0.2, rootMargin: '0px 0px -8% 0px' }
	);
	observer.observe(node);
	return () => observer.disconnect();
};
