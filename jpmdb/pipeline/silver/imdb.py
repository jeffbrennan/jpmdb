from __future__ import annotations

import polars as pl
import requests

from jpmdb.common import BRONZE_DIR, SILVER_DIR, timeit

IMDB_BASE_URL = "https://datasets.imdbws.com/"
IMDB_DATASETS = (
    "title.basics.tsv.gz",
    "title.ratings.tsv.gz",
    "title.episode.tsv.gz",
)


@timeit
def get_imdb_datasets(datasets: tuple[str, ...] = IMDB_DATASETS) -> None:
    out_dir = BRONZE_DIR / "imdb"
    out_dir.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        print(f"Downloading {dataset} ...")
        url = IMDB_BASE_URL + dataset
        out_path = out_dir / dataset
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            with out_path.open("wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)


@timeit
def parse_imdb_title_basics() -> None:
    in_file_path = BRONZE_DIR / "imdb" / "title.basics.tsv.gz"
    out_file_path = SILVER_DIR / "imdb" / "title_basics"
    out_file_path.parent.mkdir(parents=True, exist_ok=True)

    df = pl.read_csv(
        in_file_path,
        separator="\t",
        null_values=["\\N"],
        quote_char=None,
        infer_schema_length=0,
        encoding="utf8-lossy",
    )

    df_clean = (
        df.with_columns(
            pl.when(pl.col("runtimeMinutes").str.contains(r"[^0-9]"))
            .then(pl.col("runtimeMinutes"))
            .otherwise(None)
            .alias("non_numeric_runtime")
        )
        .with_columns(
            pl.when(pl.col("non_numeric_runtime").is_not_null())
            .then(pl.col("non_numeric_runtime"))
            .otherwise(pl.col("genres"))
            .alias("genres")
        )
        .with_columns(
            [
                pl.col("runtimeMinutes")
                .str.extract(r"^(\d+)$")
                .cast(pl.UInt32, strict=False),
                (pl.col("isAdult") == "1").alias("isAdult"),
                pl.col("startYear").cast(pl.UInt16, strict=False),
                pl.col("endYear").cast(pl.UInt16, strict=False),
                pl.col("genres").str.split(","),
            ]
        )
        .drop("non_numeric_runtime")
    )
    print(f"title_basics rows: {df_clean.height:,}")
    df_clean.write_delta(out_file_path, mode="overwrite")


@timeit
def parse_imdb_title_ratings() -> None:
    in_file_path = BRONZE_DIR / "imdb" / "title.ratings.tsv.gz"
    out_file_path = SILVER_DIR / "imdb" / "title_ratings"
    out_file_path.parent.mkdir(parents=True, exist_ok=True)

    df = pl.read_csv(
        in_file_path,
        separator="\t",
        null_values=["\\N"],
        quote_char=None,
    )

    df_clean = df.with_columns(
        pl.col("averageRating").cast(pl.Float32),
        pl.col("numVotes").cast(pl.UInt32),
    )
    print(f"title_ratings rows: {df_clean.height:,}")
    df_clean.write_delta(out_file_path, mode="overwrite")


@timeit
def parse_imdb_season_ratings() -> None:
    ep_path = BRONZE_DIR / "imdb" / "title.episode.tsv.gz"
    ratings_path = SILVER_DIR / "imdb" / "title_ratings"
    out_path = SILVER_DIR / "imdb" / "season_ratings"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    episodes = pl.read_csv(
        ep_path,
        separator="\t",
        null_values=["\\N"],
        quote_char=None,
        schema_overrides={
            "tconst": pl.Utf8,
            "parentTconst": pl.Utf8,
            "seasonNumber": pl.Int32,
            "episodeNumber": pl.Int32,
        },
    ).filter(pl.col("seasonNumber").is_not_null())

    ratings = pl.read_delta(str(ratings_path))

    season_ratings = (
        episodes.join(ratings, on="tconst", how="inner")
        .filter(pl.col("numVotes") > 0)
        .group_by("parentTconst", "seasonNumber")
        .agg(
            (
                (
                    pl.col("averageRating").cast(pl.Float64)
                    * pl.col("numVotes").cast(pl.Float64)
                ).sum()
                / pl.col("numVotes").cast(pl.Float64).sum()
            )
            .round(2)
            .cast(pl.Float32)
            .alias("seasonAverageRating"),
            pl.col("numVotes").cast(pl.UInt64).sum().alias("seasonNumVotes"),
            pl.len().cast(pl.UInt32).alias("seasonEpisodeCount"),
        )
        .rename({"parentTconst": "tconst", "seasonNumber": "season"})
    )

    print(f"season_ratings rows: {season_ratings.height:,}")
    season_ratings.write_delta(out_path, mode="overwrite")


def parse_imdb_datasets() -> None:
    parse_imdb_title_basics()
    parse_imdb_title_ratings()
    parse_imdb_season_ratings()


if __name__ == "__main__":
    get_imdb_datasets()
    parse_imdb_datasets()
