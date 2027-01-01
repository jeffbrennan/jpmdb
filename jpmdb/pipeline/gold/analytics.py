from __future__ import annotations

import json
import math
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from pydantic import BaseModel

from jpmdb.common import DATA_DIR, GOLD_DIR, PROJECT_ROOT, timeit

DEFAULT_EXPORT_PATH = PROJECT_ROOT / "frontend" / "src" / "lib" / "data" / "jpmdb.json"


class WatchEntry(BaseModel):
    id: str
    idx: int
    watched_year: int
    watched_order: int
    year_progress: float
    title: str
    title_original: str
    tconst: str
    format: str
    category: str
    season: int | None
    start_year: int | None
    release_age: int | None
    age_bucket: str
    release_decade: int | None
    runtime_minutes: int | None
    genres: list[str]
    rating: float
    imdb: float | None
    imdb_diff: float | None
    votes: int | None
    trend_micro: float
    trend_macro: float
    trend_year: float
    rolling_p25: float
    rolling_p75: float


class HighlightRef(BaseModel):
    id: str
    title: str
    rating: float
    imdb: float | None
    start_year: int | None
    format: str


class YearlySummary(BaseModel):
    year: int
    count: int
    mean: float
    median: float
    std: float
    p25: float
    p75: float
    pct_high: float
    pct_low: float
    mean_imdb: float | None
    mean_diff: float | None
    median_release_age: float | None
    mean_release_age: float | None
    film_count: int
    film_mean: float | None
    tv_count: int
    tv_mean: float | None
    short_count: int
    short_mean: float | None
    special_count: int
    special_mean: float | None
    new_share: float
    new_mean: float | None
    nostalgia_share: float
    nostalgia_mean: float | None
    peak: HighlightRef
    trough: HighlightRef


class FormatYearlyPoint(BaseModel):
    year: int
    format: str
    count: int
    share: float
    mean: float


class AgeBucketYearlyPoint(BaseModel):
    year: int
    bucket: str
    count: int
    share: float
    mean: float


class DecadeCell(BaseModel):
    watched_year: int
    decade: int
    count: int
    mean: float


class AgeCurvePoint(BaseModel):
    age: int
    smoothed_rating: float
    count: int


class GenreProfile(BaseModel):
    genre: str
    count: int
    mean: float
    median: float
    std: float
    mean_diff: float | None
    pct_high: float
    pct_low: float
    yearly: list[dict[str, float | int]]


class RatingBucketYear(BaseModel):
    year: int
    bins: list[int]


class ExtremeEntry(BaseModel):
    id: str
    watched_year: int
    title: str
    tconst: str
    format: str
    start_year: int | None
    rating: float
    imdb: float
    diff: float
    votes: int | None


class MetaSummary(BaseModel):
    total_watches: int
    years: list[int]
    latest_year: int
    overall_mean: float
    overall_median: float
    overall_std: float
    overall_imdb_mean: float
    overall_diff_mean: float
    film_mean: float
    tv_mean: float
    new_mean: float
    nostalgia_mean: float
    median_release_age: float


class JpmdbAnalyticsBundle(BaseModel):
    meta: MetaSummary
    yearly: list[YearlySummary]
    format_yearly: list[FormatYearlyPoint]
    age_yearly: list[AgeBucketYearlyPoint]
    decade_matrix: list[DecadeCell]
    age_curve: list[AgeCurvePoint]
    genres: list[GenreProfile]
    rating_histograms: list[RatingBucketYear]
    contrarian_loves: list[ExtremeEntry]
    contrarian_pans: list[ExtremeEntry]
    entries: list[WatchEntry]


def _round(val: float | None, digits: int = 3) -> float | None:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    return round(float(val), digits)


def lowess_smooth(
    y: np.ndarray,
    x: np.ndarray,
    frac: float = 0.05,
    it: int = 2,
) -> np.ndarray:
    """Cleveland's locally weighted linear regression (LOWESS) with tricube weights."""
    n = len(y)
    if n <= 2:
        return y.astype(float).copy()

    k = max(3, min(n, int(math.ceil(frac * n))))
    x_f = x.astype(float)
    y_f = y.astype(float)
    y_est = np.zeros(n, dtype=float)
    robust_weights = np.ones(n, dtype=float)

    for _ in range(it + 1):
        for i in range(n):
            dists = np.abs(x_f - x_f[i])
            if k < n:
                idx = np.argpartition(dists, k - 1)[:k]
            else:
                idx = np.arange(n)
            max_dist = float(np.max(dists[idx]))
            if max_dist <= 1e-12:
                w = robust_weights[idx]
            else:
                u = np.clip(dists[idx] / max_dist, 0.0, 1.0)
                w = ((1.0 - u**3) ** 3) * robust_weights[idx]

            w_sum = float(np.sum(w))
            if w_sum <= 1e-12:
                y_est[i] = float(np.mean(y_f[idx]))
                continue

            xs = x_f[idx]
            ys = y_f[idx]
            x_bar = float(np.sum(w * xs) / w_sum)
            y_bar = float(np.sum(w * ys) / w_sum)
            dx = xs - x_bar
            denom = float(np.sum(w * dx * dx))
            if denom <= 1e-12:
                y_est[i] = y_bar
            else:
                slope = float(np.sum(w * dx * (ys - y_bar)) / denom)
                y_est[i] = y_bar + slope * (x_f[i] - x_bar)

        residuals = np.abs(y_f - y_est)
        s = float(np.median(residuals))
        if s <= 1e-12:
            break
        u_res = np.clip(residuals / (6.0 * s), 0.0, 1.0)
        robust_weights = (1.0 - u_res**2) ** 2

    return y_est


def build_duckdb_analytical_views(conn: duckdb.DuckDBPyConnection) -> None:
    gold_path = (GOLD_DIR / "jpmdb").as_posix()
    conn.sql(
        f"CREATE OR REPLACE VIEW jpmdb AS SELECT * FROM delta_scan('{gold_path}')"
    )

    conn.sql(
        """
        CREATE OR REPLACE VIEW v_entries_enriched AS
        WITH base AS (
            SELECT
                watched_id,
                watched_year,
                watched_order,
                title_original,
                CASE
                    WHEN season IS NOT NULL THEN COALESCE(primaryTitle, title) || ' · S' || CAST(season AS VARCHAR)
                    ELSE COALESCE(primaryTitle, title)
                END AS display_title,
                tconst,
                category,
                season,
                titleType,
                startYear,
                runtimeMinutes,
                genres,
                CAST(rating AS DOUBLE) AS rating,
                CAST(averageRating AS DOUBLE) AS imdb,
                CAST(numVotes AS BIGINT) AS votes,
                ROW_NUMBER() OVER (ORDER BY watched_year, watched_order) - 1 AS idx,
                COUNT(*) OVER (PARTITION BY watched_year) AS year_total
            FROM jpmdb
        ),
        derived AS (
            SELECT
                *,
                CASE
                    WHEN year_total <= 1 THEN 0.5
                    ELSE CAST(watched_order - 1 AS DOUBLE) / CAST(year_total - 1 AS DOUBLE)
                END AS year_progress,
                CASE
                    WHEN category = 'short' OR titleType IN ('short', 'tvShort') THEN 'Short'
                    WHEN titleType = 'tvSpecial' THEN 'Special'
                    WHEN category = 'miniseries' OR titleType = 'tvMiniSeries' THEN 'Miniseries'
                    WHEN category = 'tv' OR titleType = 'tvSeries' THEN 'TV'
                    ELSE 'Film'
                END AS format,
                CASE
                    WHEN startYear IS NULL THEN NULL
                    WHEN watched_year - startYear < 0 THEN 0
                    ELSE watched_year - startYear
                END AS release_age,
                CASE
                    WHEN startYear IS NULL THEN NULL
                    ELSE (CAST(startYear AS INTEGER) / 10) * 10
                END AS release_decade,
                CASE
                    WHEN imdb IS NULL THEN NULL
                    ELSE rating - imdb
                END AS imdb_diff
            FROM base
        )
        SELECT
            *,
            CASE
                WHEN release_age IS NULL THEN 'Unknown'
                WHEN release_age <= 1 THEN 'New Release'
                WHEN release_age <= 5 THEN 'Recent'
                WHEN release_age <= 15 THEN 'Catalog'
                ELSE 'Nostalgia'
            END AS age_bucket
        FROM derived
        ORDER BY idx
        """
    )

    conn.sql(
        """
        CREATE OR REPLACE VIEW v_yearly_summary AS
        SELECT
            watched_year AS year,
            COUNT(*) AS count,
            AVG(rating) AS mean,
            MEDIAN(rating) AS median,
            STDDEV_SAMP(rating) AS std,
            QUANTILE_CONT(rating, 0.25) AS p25,
            QUANTILE_CONT(rating, 0.75) AS p75,
            AVG(CASE WHEN rating >= 8.5 THEN 1.0 ELSE 0.0 END) AS pct_high,
            AVG(CASE WHEN rating <= 4.5 THEN 1.0 ELSE 0.0 END) AS pct_low,
            AVG(imdb) AS mean_imdb,
            AVG(imdb_diff) AS mean_diff,
            MEDIAN(release_age) AS median_release_age,
            AVG(release_age) AS mean_release_age,
            COUNT(*) FILTER (WHERE format = 'Film') AS film_count,
            AVG(rating) FILTER (WHERE format = 'Film') AS film_mean,
            COUNT(*) FILTER (WHERE format IN ('TV', 'Miniseries')) AS tv_count,
            AVG(rating) FILTER (WHERE format IN ('TV', 'Miniseries')) AS tv_mean,
            COUNT(*) FILTER (WHERE format = 'Short') AS short_count,
            AVG(rating) FILTER (WHERE format = 'Short') AS short_mean,
            COUNT(*) FILTER (WHERE format = 'Special') AS special_count,
            AVG(rating) FILTER (WHERE format = 'Special') AS special_mean,
            AVG(CASE WHEN age_bucket = 'New Release' THEN 1.0 ELSE 0.0 END) AS new_share,
            AVG(rating) FILTER (WHERE age_bucket = 'New Release') AS new_mean,
            AVG(CASE WHEN age_bucket = 'Nostalgia' THEN 1.0 ELSE 0.0 END) AS nostalgia_share,
            AVG(rating) FILTER (WHERE age_bucket = 'Nostalgia') AS nostalgia_mean
        FROM v_entries_enriched
        GROUP BY watched_year
        ORDER BY watched_year
        """
    )

    conn.sql(
        """
        CREATE OR REPLACE VIEW v_format_yearly AS
        WITH grouped AS (
            SELECT
                watched_year AS year,
                CASE
                    WHEN format = 'Miniseries' THEN 'TV'
                    ELSE format
                END AS format,
                COUNT(*) AS count,
                AVG(rating) AS mean
            FROM v_entries_enriched
            GROUP BY 1, 2
        )
        SELECT
            year,
            format,
            count,
            CAST(count AS DOUBLE) / SUM(count) OVER (PARTITION BY year) AS share,
            mean
        FROM grouped
        ORDER BY year, format
        """
    )

    conn.sql(
        """
        CREATE OR REPLACE VIEW v_age_bucket_yearly AS
        WITH grouped AS (
            SELECT
                watched_year AS year,
                age_bucket AS bucket,
                COUNT(*) AS count,
                AVG(rating) AS mean
            FROM v_entries_enriched
            WHERE age_bucket != 'Unknown'
            GROUP BY 1, 2
        )
        SELECT
            year,
            bucket,
            count,
            CAST(count AS DOUBLE) / SUM(count) OVER (PARTITION BY year) AS share,
            mean
        FROM grouped
        ORDER BY year, bucket
        """
    )

    conn.sql(
        """
        CREATE OR REPLACE VIEW v_decade_matrix AS
        SELECT
            watched_year,
            CASE
                WHEN release_decade < 1950 THEN 1940
                ELSE release_decade
            END AS decade,
            COUNT(*) AS count,
            AVG(rating) AS mean
        FROM v_entries_enriched
        WHERE release_decade IS NOT NULL
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    )


def _compute_rolling_band(
    values: np.ndarray, window: int = 25
) -> tuple[np.ndarray, np.ndarray]:
    n = len(values)
    half = window // 2
    p25 = np.empty(n, dtype=float)
    p75 = np.empty(n, dtype=float)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        seg = values[lo:hi]
        p25[i] = float(np.percentile(seg, 25))
        p75[i] = float(np.percentile(seg, 75))
    return p25, p75


@timeit
def build_analytics_bundle() -> JpmdbAnalyticsBundle:
    db_path = DATA_DIR / "jpmdb.duckdb"
    conn = duckdb.connect(str(db_path))
    build_duckdb_analytical_views(conn)

    entries_pl = conn.sql("SELECT * FROM v_entries_enriched").pl()
    yearly_pl = conn.sql("SELECT * FROM v_yearly_summary").pl()
    format_pl = conn.sql("SELECT * FROM v_format_yearly").pl()
    age_pl = conn.sql("SELECT * FROM v_age_bucket_yearly").pl()
    decade_pl = conn.sql("SELECT * FROM v_decade_matrix").pl()
    conn.close()

    ratings_arr = entries_pl["rating"].to_numpy().astype(float)
    idx_arr = entries_pl["idx"].to_numpy().astype(float)

    micro_trend = lowess_smooth(ratings_arr, idx_arr, frac=0.032)
    macro_trend = lowess_smooth(ratings_arr, idx_arr, frac=0.11)
    rolling_p25, rolling_p75 = _compute_rolling_band(ratings_arr, window=27)

    # Per-year intra-year LOWESS curve
    year_trend = np.zeros(len(ratings_arr), dtype=float)
    years_arr = entries_pl["watched_year"].to_numpy()
    for yr in sorted(set(int(y) for y in years_arr)):
        mask = years_arr == yr
        yr_ratings = ratings_arr[mask]
        yr_x = np.arange(len(yr_ratings), dtype=float)
        year_trend[mask] = lowess_smooth(yr_ratings, yr_x, frac=0.18)

    entries_enriched = entries_pl.with_columns(
        pl.Series("trend_micro", micro_trend),
        pl.Series("trend_macro", macro_trend),
        pl.Series("trend_year", year_trend),
        pl.Series("rolling_p25", rolling_p25),
        pl.Series("rolling_p75", rolling_p75),
    )

    entries: list[WatchEntry] = []
    for row in entries_enriched.to_dicts():
        genres_raw = row["genres"]
        genres_list = (
            [g for g in genres_raw if g] if isinstance(genres_raw, list) else []
        )
        entries.append(
            WatchEntry(
                id=str(row["watched_id"]),
                idx=int(row["idx"]),
                watched_year=int(row["watched_year"]),
                watched_order=int(row["watched_order"]),
                year_progress=round(float(row["year_progress"]), 4),
                title=str(row["display_title"]),
                title_original=str(row["title_original"]),
                tconst=str(row["tconst"]),
                format=str(row["format"]),
                category=str(row["category"]),
                season=int(row["season"]) if row["season"] is not None else None,
                start_year=(
                    int(row["startYear"]) if row["startYear"] is not None else None
                ),
                release_age=(
                    int(row["release_age"]) if row["release_age"] is not None else None
                ),
                age_bucket=str(row["age_bucket"]),
                release_decade=(
                    int(row["release_decade"])
                    if row["release_decade"] is not None
                    else None
                ),
                runtime_minutes=(
                    int(row["runtimeMinutes"])
                    if row["runtimeMinutes"] is not None
                    else None
                ),
                genres=genres_list,
                rating=round(float(row["rating"]), 2),
                imdb=_round(row["imdb"], 2),
                imdb_diff=_round(row["imdb_diff"], 2),
                votes=int(row["votes"]) if row["votes"] is not None else None,
                trend_micro=round(float(row["trend_micro"]), 3),
                trend_macro=round(float(row["trend_macro"]), 3),
                trend_year=round(float(row["trend_year"]), 3),
                rolling_p25=round(float(row["rolling_p25"]), 3),
                rolling_p75=round(float(row["rolling_p75"]), 3),
            )
        )

    by_year: dict[int, list[WatchEntry]] = {}
    for entry in entries:
        by_year.setdefault(entry.watched_year, []).append(entry)

    yearly_models: list[YearlySummary] = []
    for row in yearly_pl.to_dicts():
        yr = int(row["year"])
        yr_entries = by_year[yr]
        peak_e = max(yr_entries, key=lambda e: (e.rating, e.votes or 0))
        trough_e = min(yr_entries, key=lambda e: (e.rating, -(e.votes or 0)))
        yearly_models.append(
            YearlySummary(
                year=yr,
                count=int(row["count"]),
                mean=round(float(row["mean"]), 3),
                median=round(float(row["median"]), 2),
                std=round(float(row["std"]), 3),
                p25=round(float(row["p25"]), 2),
                p75=round(float(row["p75"]), 2),
                pct_high=round(float(row["pct_high"]), 4),
                pct_low=round(float(row["pct_low"]), 4),
                mean_imdb=_round(row["mean_imdb"], 3),
                mean_diff=_round(row["mean_diff"], 3),
                median_release_age=_round(row["median_release_age"], 1),
                mean_release_age=_round(row["mean_release_age"], 2),
                film_count=int(row["film_count"]),
                film_mean=_round(row["film_mean"], 3),
                tv_count=int(row["tv_count"]),
                tv_mean=_round(row["tv_mean"], 3),
                short_count=int(row["short_count"]),
                short_mean=_round(row["short_mean"], 3),
                special_count=int(row["special_count"]),
                special_mean=_round(row["special_mean"], 3),
                new_share=round(float(row["new_share"]), 4),
                new_mean=_round(row["new_mean"], 3),
                nostalgia_share=round(float(row["nostalgia_share"]), 4),
                nostalgia_mean=_round(row["nostalgia_mean"], 3),
                peak=HighlightRef(
                    id=peak_e.id,
                    title=peak_e.title,
                    rating=peak_e.rating,
                    imdb=peak_e.imdb,
                    start_year=peak_e.start_year,
                    format=peak_e.format,
                ),
                trough=HighlightRef(
                    id=trough_e.id,
                    title=trough_e.title,
                    rating=trough_e.rating,
                    imdb=trough_e.imdb,
                    start_year=trough_e.start_year,
                    format=trough_e.format,
                ),
            )
        )

    # Release-age LOWESS curve (0..65 years)
    age_valid = entries_pl.filter(
        pl.col("release_age").is_not_null() & (pl.col("release_age") <= 65)
    )
    ages_x = age_valid["release_age"].to_numpy().astype(float)
    ages_y = age_valid["rating"].to_numpy().astype(float)
    age_smooth_y = lowess_smooth(ages_y, ages_x, frac=0.35)
    age_counts = dict(age_valid.group_by("release_age").len().iter_rows())
    age_smooth_map: dict[int, list[float]] = {}
    for ax, ay in zip(ages_x, age_smooth_y, strict=True):
        age_smooth_map.setdefault(int(round(float(ax))), []).append(float(ay))
    age_curve = [
        AgeCurvePoint(
            age=age,
            smoothed_rating=round(float(np.mean(vals)), 3),
            count=int(age_counts.get(age, 0)),
        )
        for age, vals in sorted(age_smooth_map.items())
    ]

    # Genre profiles (genres with >= 40 entries)
    genre_exploded = (
        entries_pl.select("watched_year", "rating", "imdb_diff", "genres")
        .explode("genres")
        .rename({"genres": "genre"})
        .filter(pl.col("genre").is_not_null() & (pl.col("genre") != ""))
    )
    genre_stats = (
        genre_exploded.group_by("genre")
        .agg(
            pl.len().alias("count"),
            pl.col("rating").mean().alias("mean"),
            pl.col("rating").median().alias("median"),
            pl.col("rating").std().alias("std"),
            pl.col("imdb_diff").mean().alias("mean_diff"),
            (pl.col("rating") >= 8.5).mean().alias("pct_high"),
            (pl.col("rating") <= 4.5).mean().alias("pct_low"),
        )
        .filter(pl.col("count") >= 40)
        .sort("mean", descending=True)
    )
    genre_yearly_df = (
        genre_exploded.group_by("genre", "watched_year")
        .agg(pl.len().alias("count"), pl.col("rating").mean().alias("mean"))
        .sort("watched_year")
    )
    genre_yearly_map: dict[str, list[dict[str, float | int]]] = {}
    for row in genre_yearly_df.to_dicts():
        genre_yearly_map.setdefault(str(row["genre"]), []).append(
            {
                "year": int(row["watched_year"]),
                "count": int(row["count"]),
                "mean": round(float(row["mean"]), 2),
            }
        )

    genres = [
        GenreProfile(
            genre=str(r["genre"]),
            count=int(r["count"]),
            mean=round(float(r["mean"]), 3),
            median=round(float(r["median"]), 2),
            std=round(float(r["std"]), 3),
            mean_diff=_round(r["mean_diff"], 3),
            pct_high=round(float(r["pct_high"]), 4),
            pct_low=round(float(r["pct_low"]), 4),
            yearly=genre_yearly_map.get(str(r["genre"]), []),
        )
        for r in genre_stats.to_dicts()
    ]

    # Per-year 10-bin histograms (0-1, 1-2, ..., 9-10)
    rating_histograms: list[RatingBucketYear] = []
    for yr in sorted(by_year.keys()):
        bins = [0] * 10
        for e in by_year[yr]:
            b = min(9, max(0, int(math.floor(e.rating))))
            bins[b] += 1
        rating_histograms.append(RatingBucketYear(year=yr, bins=bins))

    rated_with_imdb = [
        e
        for e in entries
        if e.imdb is not None and e.imdb_diff is not None and (e.votes or 0) >= 5000
    ]
    contrarian_loves = [
        ExtremeEntry(
            id=e.id,
            watched_year=e.watched_year,
            title=e.title,
            tconst=e.tconst,
            format=e.format,
            start_year=e.start_year,
            rating=e.rating,
            imdb=e.imdb or 0.0,
            diff=e.imdb_diff or 0.0,
            votes=e.votes,
        )
        for e in sorted(rated_with_imdb, key=lambda x: x.imdb_diff or 0.0, reverse=True)[
            :18
        ]
    ]
    contrarian_pans = [
        ExtremeEntry(
            id=e.id,
            watched_year=e.watched_year,
            title=e.title,
            tconst=e.tconst,
            format=e.format,
            start_year=e.start_year,
            rating=e.rating,
            imdb=e.imdb or 0.0,
            diff=e.imdb_diff or 0.0,
            votes=e.votes,
        )
        for e in sorted(rated_with_imdb, key=lambda x: x.imdb_diff or 0.0)[:18]
    ]

    film_ratings = [e.rating for e in entries if e.format == "Film"]
    tv_ratings = [e.rating for e in entries if e.format in ("TV", "Miniseries")]
    new_ratings = [e.rating for e in entries if e.age_bucket == "New Release"]
    nost_ratings = [e.rating for e in entries if e.age_bucket == "Nostalgia"]
    imdb_vals = [e.imdb for e in entries if e.imdb is not None]
    diff_vals = [e.imdb_diff for e in entries if e.imdb_diff is not None]
    age_vals = [e.release_age for e in entries if e.release_age is not None]

    years_sorted = sorted(by_year.keys())
    meta = MetaSummary(
        total_watches=len(entries),
        years=years_sorted,
        latest_year=years_sorted[-1],
        overall_mean=round(float(np.mean(ratings_arr)), 3),
        overall_median=round(float(np.median(ratings_arr)), 2),
        overall_std=round(float(np.std(ratings_arr, ddof=1)), 3),
        overall_imdb_mean=round(float(np.mean(imdb_vals)), 3),
        overall_diff_mean=round(float(np.mean(diff_vals)), 3),
        film_mean=round(float(np.mean(film_ratings)), 3),
        tv_mean=round(float(np.mean(tv_ratings)), 3),
        new_mean=round(float(np.mean(new_ratings)), 3),
        nostalgia_mean=round(float(np.mean(nost_ratings)), 3),
        median_release_age=round(float(np.median(age_vals)), 1),
    )

    return JpmdbAnalyticsBundle(
        meta=meta,
        yearly=yearly_models,
        format_yearly=[
            FormatYearlyPoint(
                year=int(r["year"]),
                format=str(r["format"]),
                count=int(r["count"]),
                share=round(float(r["share"]), 4),
                mean=round(float(r["mean"]), 3),
            )
            for r in format_pl.to_dicts()
        ],
        age_yearly=[
            AgeBucketYearlyPoint(
                year=int(r["year"]),
                bucket=str(r["bucket"]),
                count=int(r["count"]),
                share=round(float(r["share"]), 4),
                mean=round(float(r["mean"]), 3),
            )
            for r in age_pl.to_dicts()
        ],
        decade_matrix=[
            DecadeCell(
                watched_year=int(r["watched_year"]),
                decade=int(r["decade"]),
                count=int(r["count"]),
                mean=round(float(r["mean"]), 3),
            )
            for r in decade_pl.to_dicts()
        ],
        age_curve=age_curve,
        genres=genres,
        rating_histograms=rating_histograms,
        contrarian_loves=contrarian_loves,
        contrarian_pans=contrarian_pans,
        entries=entries,
    )


def export_analytics_json(out_path: Path | None = None) -> Path:
    target = out_path or DEFAULT_EXPORT_PATH
    bundle = build_analytics_bundle()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(bundle.model_dump(), separators=(",", ":")),
        encoding="utf-8",
    )
    size_kb = target.stat().st_size / 1024
    print(
        f"Exported analytics bundle ({bundle.meta.total_watches} watches, {size_kb:.1f} KB) to {target}"
    )
    return target


def main() -> None:
    export_analytics_json()


if __name__ == "__main__":
    main()
