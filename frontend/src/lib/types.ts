export interface WatchEntry {
	id: string;
	idx: number;
	watched_year: number;
	watched_order: number;
	year_progress: number;
	title: string;
	title_original: string;
	tconst: string;
	format: 'Film' | 'TV' | 'Miniseries' | 'Short' | 'Special' | string;
	category: string;
	season: number | null;
	start_year: number | null;
	release_age: number | null;
	age_bucket: 'New Release' | 'Recent' | 'Catalog' | 'Nostalgia' | 'Unknown' | string;
	release_decade: number | null;
	runtime_minutes: number | null;
	genres: string[];
	rating: number;
	imdb: number | null;
	imdb_diff: number | null;
	votes: number | null;
	trend_micro: number;
	trend_macro: number;
	trend_year: number;
	rolling_p25: number;
	rolling_p75: number;
}

export interface HighlightRef {
	id: string;
	title: string;
	rating: number;
	imdb: number | null;
	start_year: number | null;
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
	format: string;
	count: number;
	share: number;
	mean: number;
}

export interface AgeBucketYearlyPoint {
	year: number;
	bucket: string;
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
}

export interface JpmdbAnalyticsBundle {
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
