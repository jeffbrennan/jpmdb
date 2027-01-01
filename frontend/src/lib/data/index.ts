import rawBundle from './jpmdb.json';
import type { JpmdbAnalyticsBundle } from '$lib/types';

export const jpmdb = rawBundle as JpmdbAnalyticsBundle;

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

/** Smooth Catmull-Rom to cubic Bezier SVG path for organic barometer curves */
export function smoothPath(points: [number, number][], tension = 0.22): string {
	if (points.length === 0) return '';
	if (points.length === 1) return `M ${points[0][0].toFixed(1)} ${points[0][1].toFixed(1)}`;
	let d = `M ${points[0][0].toFixed(1)} ${points[0][1].toFixed(1)}`;
	for (let i = 0; i < points.length - 1; i++) {
		const p0 = points[Math.max(0, i - 1)];
		const p1 = points[i];
		const p2 = points[i + 1];
		const p3 = points[Math.min(points.length - 1, i + 2)];
		const cp1x = p1[0] + (p2[0] - p0[0]) * tension;
		const cp1y = p1[1] + (p2[1] - p0[1]) * tension;
		const cp2x = p2[0] - (p3[0] - p1[0]) * tension;
		const cp2y = p2[1] - (p3[1] - p1[1]) * tension;
		d += ` C ${cp1x.toFixed(1)} ${cp1y.toFixed(1)}, ${cp2x.toFixed(1)} ${cp2y.toFixed(1)}, ${p2[0].toFixed(1)} ${p2[1].toFixed(1)}`;
	}
	return d;
}
