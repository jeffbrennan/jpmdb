from __future__ import annotations

import polars as pl

from jpmdb.common import GOLD_DIR, SILVER_DIR


def main() -> None:
    jpmdb_silver = pl.read_delta(str(SILVER_DIR / "jpmdb" / "stg_jpmdb_combined"))
    imdb_data = (
        pl.read_delta(str(SILVER_DIR / "imdb" / "title_basics"))
        .join(
            pl.read_delta(str(SILVER_DIR / "imdb" / "title_ratings")),
            on="tconst",
            how="left",
        )
        .select(
            "tconst",
            "primaryTitle",
            "originalTitle",
            "titleType",
            "startYear",
            "runtimeMinutes",
            "genres",
            "averageRating",
            "numVotes",
        )
    )

    season_ratings_path = SILVER_DIR / "imdb" / "season_ratings"
    season_ratings = (
        pl.read_delta(str(season_ratings_path))
        if season_ratings_path.exists()
        else pl.DataFrame(
            schema={
                "tconst": pl.Utf8,
                "season": pl.Int32,
                "seasonAverageRating": pl.Float32,
                "seasonNumVotes": pl.UInt64,
                "seasonEpisodeCount": pl.UInt32,
            }
        )
    )

    drop_cols = [
        c
        for c in ("manually_approved", "manually_reviewed_at")
        if c in jpmdb_silver.columns
    ]
    combined = (
        jpmdb_silver.with_columns(pl.col("season").cast(pl.Int32))
        .join(imdb_data, on="tconst", how="left")
        .join(season_ratings, on=["tconst", "season"], how="left")
        .with_columns(
            pl.col("seasonAverageRating").is_not_null().alias("imdb_is_season"),
            pl.coalesce(
                pl.col("seasonAverageRating"),
                pl.col("averageRating"),
            ).alias("averageRating"),
            pl.coalesce(
                pl.col("seasonNumVotes").cast(pl.UInt64),
                pl.col("numVotes").cast(pl.UInt64),
            ).alias("numVotes"),
        )
        .drop(
            [
                *drop_cols,
                "seasonAverageRating",
                "seasonNumVotes",
                "seasonEpisodeCount",
            ]
        )
        .sort("watched_id")
    )

    season_matched = combined.filter(pl.col("imdb_is_season")).height
    out_path = GOLD_DIR / "jpmdb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.write_delta(
        str(out_path),
        mode="overwrite",
        delta_write_options={"schema_mode": "overwrite"},
    )
    print(
        f"Wrote {combined.height} records to {out_path} "
        f"({season_matched} TV entries using season-specific IMDb ratings)"
    )


if __name__ == "__main__":
    main()
