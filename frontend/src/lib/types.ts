export interface WatchEntry {
	id: string;
	idx: number;
	watched_year: number;
	watched_order: number;
	year_progress: number;
	title: string;
	title_original: string;
	tconst: string;
	format: 'Film' | 'TV' | 'Miniseries' | 'Short' | 'Special';
	category: string;
	season: number | null;
	start_year: number | null;
	release_age: number | null;
	age_bucket: 'New Release' | 'Recent' | 'Catalog' | 'Nostalgia' | 'Unknown';
	release_decade: number | null;
	runtime_minutes: number | null;
	genres: string[];
	rating: number;
	imdb: number | null;
	imdb_diff: number | null;
	imdb_is_season: boolean;
	votes: number | null;
	trend_micro: number;
	trend_macro: number;
	trend_year: number;
	rolling_p25: number;
	rolling_p75: number;
}

/** A movie he has not logged, such as a wedding pick. */
export type UnwatchedTitle = Pick<
	WatchEntry,
	'tconst' | 'title' | 'format' | 'start_year' | 'runtime_minutes' | 'genres' | 'imdb' | 'votes'
>;

export type Title = WatchEntry | UnwatchedTitle;

export interface TitleCredits {
	directors: string[];
	creators: string[];
	cast: { name: string; role: string | null }[];
}

export interface HighlightRef {
	id: string;
	title: string;
	tconst: string;
	rating: number;
	imdb: number | null;
	start_year: number | null;
	watched_year: number;
	format: string;
}

export interface YearlySummary {
	year: number;
	count: number;
	mean: number;
	median: number;
	std: number;
	p25: number;
	p75: number;
	pct_high: number;
	pct_low: number;
	mean_imdb: number | null;
	mean_diff: number | null;
	median_release_age: number | null;
	mean_release_age: number | null;
	film_count: number;
	film_mean: number | null;
	tv_count: number;
	tv_mean: number | null;
	short_count: number;
	short_mean: number | null;
	special_count: number;
	special_mean: number | null;
	new_share: number;
	new_mean: number | null;
	nostalgia_share: number;
	nostalgia_mean: number | null;
	peak: HighlightRef;
	trough: HighlightRef;
}

export interface FormatYearlyPoint {
	year: number;
	format: 'Film' | 'TV' | 'Short' | 'Special';
	count: number;
	share: number;
	mean: number;
}

export interface AgeBucketYearlyPoint {
	year: number;
	bucket: 'New Release' | 'Recent' | 'Catalog' | 'Nostalgia';
	count: number;
	share: number;
	mean: number;
}

export interface DecadeCell {
	watched_year: number;
	decade: number;
	count: number;
	mean: number;
}

export interface AgeCurvePoint {
	age: number;
	smoothed_rating: number;
	count: number;
}

export interface GenreProfile {
	genre: string;
	count: number;
	mean: number;
	median: number;
	std: number;
	mean_diff: number | null;
	pct_high: number;
	pct_low: number;
	yearly: { year: number; count: number; mean: number }[];
	top_titles: HighlightRef[];
}

export interface RatingBucketYear {
	year: number;
	bins: number[];
}

export interface ExtremeEntry {
	id: string;
	watched_year: number;
	title: string;
	tconst: string;
	format: string;
	start_year: number | null;
	rating: number;
	imdb: number;
	imdb_is_season: boolean;
	diff: number;
	votes: number | null;
}

export interface MetaSummary {
	total_watches: number;
	years: number[];
	latest_year: number;
	overall_mean: number;
	overall_median: number;
	overall_std: number;
	overall_imdb_mean: number;
	overall_diff_mean: number;
	film_mean: number;
	tv_mean: number;
	new_mean: number;
	nostalgia_mean: number;
	median_release_age: number;
	top_latest: HighlightRef[];
	top_nostalgia_latest: HighlightRef[];
}

export interface JpmdbBundle {
	meta: MetaSummary;
	yearly: YearlySummary[];
	format_yearly: FormatYearlyPoint[];
	age_yearly: AgeBucketYearlyPoint[];
	decade_matrix: DecadeCell[];
	age_curve: AgeCurvePoint[];
	genres: GenreProfile[];
	rating_histograms: RatingBucketYear[];
	contrarian_loves: ExtremeEntry[];
	contrarian_pans: ExtremeEntry[];
	entries: WatchEntry[];
}
