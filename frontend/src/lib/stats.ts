import { fmtRating, jpmdb } from '$lib/data';
import type { WatchEntry } from '$lib/types';

/** How a watch "popped": the one color language used across the page. */
export type Tier = 'golden' | 'popped' | 'burnt';

export const YEAR = jpmdb.meta.latest_year;
export const watches = jpmdb.entries.filter((e) => e.watched_year === YEAR);

export function tier(rating: number): Tier {
	if (rating >= 9) return 'golden';
	if (rating < 5) return 'burnt';
	return 'popped';
}

export function mean(vals: number[]): number {
	return vals.reduce((s, v) => s + v, 0) / vals.length;
}

export function quantile(vals: number[], p: number): number {
	const sorted = [...vals].sort((a, b) => a - b);
	const i = (sorted.length - 1) * p;
	const lo = Math.floor(i);
	return sorted[lo] + (sorted[Math.ceil(i)] - sorted[lo]) * (i - lo);
}

export interface Spread {
	lo: number;
	mid: number;
	hi: number;
	count: number;
}

/** Middle half of the scores, plus the average. */
export function spread(entries: WatchEntry[]): Spread {
	const r = entries.map((e) => e.rating);
	return { lo: quantile(r, 0.25), mid: mean(r), hi: quantile(r, 0.75), count: r.length };
}

/** Three headline numbers for a set of watches, next to the same numbers for the rest. */
export function compare(now: WatchEntry[], rest: WatchEntry[]) {
	const a = now.map((e) => e.rating);
	const b = rest.map((e) => e.rating);
	const loved = (r: number[]) => `${Math.round((r.filter((v) => v >= 9).length / r.length) * 100)}%`;
	return [
		{ label: 'Average', now: fmtRating(mean(a)), usual: fmtRating(mean(b)) },
		{ label: 'Middle score', now: fmtRating(quantile(a, 0.5)), usual: fmtRating(quantile(b, 0.5)) },
		{ label: '9 and up', now: loved(a), usual: loved(b) }
	];
}

export const isShow = (e: WatchEntry) => e.format === 'TV' || e.format === 'Miniseries';

/** Stable pseudo-random 0..1, so server and client render the same scatter. */
export function jitter(seed: number): number {
	const x = Math.sin(seed * 127.1 + 311.7) * 43758.5453;
	return x - Math.floor(x);
}
