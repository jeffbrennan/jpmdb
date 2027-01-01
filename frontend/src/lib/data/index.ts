import rawBundle from './jpmdb.json';
import rawPicks from './picks.json';
import type { JpmdbBundle, TitleCredits, UnwatchedTitle } from '$lib/types';

export const jpmdb = rawBundle as JpmdbBundle;
export const weddingPicks = rawPicks as UnwatchedTitle[];

/** Directors and cast by IMDb id. Kept out of the main bundle and loaded after the page. */
export async function loadCredits(): Promise<Record<string, TitleCredits>> {
	return (await import('./credits.json')).default as Record<string, TitleCredits>;
}

export function imdbUrl(tconst: string): string {
	return `https://www.imdb.com/title/${tconst}/`;
}

export function fmtRating(val: number | null | undefined, digits = 1): string {
	if (val == null || Number.isNaN(val)) return '—';
	return val.toFixed(digits);
}

export function fmtSigned(val: number | null | undefined, digits = 1): string {
	if (val == null || Number.isNaN(val)) return '—';
	const sign = val > 0 ? '+' : '';
	return `${sign}${val.toFixed(digits)}`;
}

export const fmtDiff = fmtSigned;

export function fmtVotes(val: number | null | undefined): string {
	if (val == null) return '—';
	if (val >= 1_000_000) return `${(val / 1_000_000).toFixed(1)}M`;
	if (val >= 1_000) return `${(val / 1_000).toFixed(0)}K`;
	return `${val}`;
}

export function formatColor(format: string): string {
	switch (format) {
		case 'TV':
		case 'Miniseries':
			return 'var(--cobalt)';
		case 'Short':
			return 'var(--ochre)';
		case 'Special':
			return 'var(--sage)';
		default:
			return 'var(--vermilion)';
	}
}

export function eraColor(bucket: string): string {
	switch (bucket) {
		case 'New Release':
			return 'var(--vermilion)';
		case 'Recent':
			return 'var(--cobalt)';
		case 'Catalog':
			return 'var(--sage)';
		case 'Nostalgia':
			return 'var(--ochre)';
		default:
			return 'var(--ink-faint)';
	}
}

export function diffColor(diff: number | null): string {
	if (diff == null) return 'var(--ink-faint)';
	if (diff >= 0.75) return 'var(--vermilion)';
	if (diff <= -0.75) return 'var(--cobalt)';
	return 'var(--ink-muted)';
}
