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

    drop_cols = [
        c
        for c in ("manually_approved", "manually_reviewed_at")
        if c in jpmdb_silver.columns
    ]
    combined = (
        jpmdb_silver.join(imdb_data, on="tconst", how="left")
        .drop(drop_cols)
        .sort("watched_id")
    )

    out_path = GOLD_DIR / "jpmdb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.write_delta(
        str(out_path),
        mode="overwrite",
        delta_write_options={"schema_mode": "overwrite"},
    )
    print(f"Wrote {combined.height} records to {out_path}")


if __name__ == "__main__":
    main()
