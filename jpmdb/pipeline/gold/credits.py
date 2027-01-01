"""Export directors, creators and top-billed cast for every title on the page.

That is everything in the log, plus the wedding picks, which are not in the log
and so also need their basic details exported here.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import polars as pl
from pydantic import BaseModel

from jpmdb.common import BRONZE_DIR, GOLD_DIR, PROJECT_ROOT, SILVER_DIR, timeit
from jpmdb.pipeline.silver.imdb import get_imdb_datasets

CREDITS_DATASETS = ("title.principals.tsv.gz", "name.basics.tsv.gz")
FRONTEND_DATA_DIR = PROJECT_ROOT / "frontend" / "src" / "lib" / "data"
DEFAULT_EXPORT_PATH = FRONTEND_DATA_DIR / "credits.json"
PICKS_EXPORT_PATH = FRONTEND_DATA_DIR / "picks.json"
PICKS_PATH = Path(__file__).resolve().parent.parent / "wedding_picks.json"
CAST_LIMIT = 10  # the pop-up shows the first 6; the rest are for search
CAST_CATEGORIES = ("actor", "actress", "self")
CREATOR_JOBS = ("creator", "created ", "series created by")


class CastMember(BaseModel):
    name: str
    role: str | None


class TitleCredits(BaseModel):
    directors: list[str]
    creators: list[str]
    cast: list[CastMember]


class UnwatchedTitle(BaseModel):
    tconst: str
    title: str
    format: str
    start_year: int | None
    runtime_minutes: int | None
    genres: list[str]
    imdb: float | None
    votes: int | None


def parse_role(characters: str | None) -> str | None:
    """IMDb stores characters as a JSON list, e.g. '["Dana","Dana\\'s twin"]'."""
    if not characters:
        return None
    try:
        names = json.loads(characters)
    except json.JSONDecodeError:
        return None
    return " / ".join(str(n) for n in names[:2]) or None


def group_credits(rows: list[dict]) -> dict[str, TitleCredits]:
    """Group principals rows, already in billing order, by title."""
    out: dict[str, TitleCredits] = {}
    for r in rows:
        credits = out.setdefault(
            r["tconst"], TitleCredits(directors=[], creators=[], cast=[])
        )
        name, category = r["name"], r["category"]
        if category == "director":
            if name not in credits.directors:
                credits.directors.append(name)
        elif category in CAST_CATEGORIES:
            seen = {c.name for c in credits.cast}
            if len(credits.cast) < CAST_LIMIT and name not in seen:
                credits.cast.append(
                    CastMember(name=name, role=parse_role(r["characters"]))
                )
        elif (r["job"] or "").lower().startswith(CREATOR_JOBS):
            if name not in credits.creators:
                credits.creators.append(name)
    return out


@timeit
def load_principals(tconsts: list[str]) -> list[dict]:
    principals, names = (str(BRONZE_DIR / "imdb" / d) for d in CREDITS_DATASETS)
    options = "delim='\t', header=true, quote='', nullstr='\\N', all_varchar=true"
    watched = pl.DataFrame({"tconst": tconsts})
    with duckdb.connect() as con:
        con.register("watched", watched)
        con.execute(
            f"""
            create temp table credited as
            select tconst, cast(ordering as integer) as ordering,
                   nconst, category, job, characters
            from read_csv(?, {options})
            semi join watched using (tconst)
            """,
            [principals],
        )
        return (
            con.execute(
                f"""
                select c.tconst, c.category, c.job, c.characters,
                       n.primaryName as name
                from credited c
                join read_csv(?, {options}) n using (nconst)
                where n.primaryName is not null
                order by c.tconst, c.ordering
                """,
                [names],
            )
            .pl()
            .to_dicts()
        )


def export_picks_json(tconsts: list[str]) -> None:
    """Basic details for the wedding picks, in the order they are listed."""
    rows = (
        pl.DataFrame({"tconst": tconsts})
        .join(
            pl.read_delta(str(SILVER_DIR / "imdb" / "title_basics")),
            on="tconst",
            how="inner",
            maintain_order="left",
        )
        .join(
            pl.read_delta(str(SILVER_DIR / "imdb" / "title_ratings")),
            on="tconst",
            how="left",
            maintain_order="left",
        )
        .to_dicts()
    )
    if len(rows) != len(tconsts):
        raise ValueError(f"Unknown IMDb id in {PICKS_PATH}")
    picks = [
        UnwatchedTitle(
            tconst=r["tconst"],
            title=r["primaryTitle"],
            format="Film",
            start_year=r["startYear"],
            runtime_minutes=r["runtimeMinutes"],
            genres=r["genres"] or [],
            imdb=None if r["averageRating"] is None else round(r["averageRating"], 1),
            votes=r["numVotes"],
        )
        for r in rows
    ]
    PICKS_EXPORT_PATH.write_text(
        json.dumps([p.model_dump(mode="json") for p in picks], separators=(",", ":"))
    )
    print(f"Exported {len(picks)} wedding picks to {PICKS_EXPORT_PATH}")


def export_credits_json(out_path: Path | None = None) -> Path:
    missing = tuple(
        d for d in CREDITS_DATASETS if not (BRONZE_DIR / "imdb" / d).exists()
    )
    if missing:
        get_imdb_datasets(missing)

    watched = pl.read_delta(str(GOLD_DIR / "jpmdb"))
    picks: list[str] = json.loads(PICKS_PATH.read_text())
    export_picks_json(picks)
    tconsts = sorted({*watched["tconst"].drop_nulls().to_list(), *picks})
    credits = group_credits(load_principals(tconsts))

    target = out_path or DEFAULT_EXPORT_PATH
    target.write_text(
        json.dumps(
            {k: v.model_dump(mode="json") for k, v in credits.items()},
            separators=(",", ":"),
            ensure_ascii=False,
        )
    )
    print(
        f"Exported credits for {len(credits)} of {len(tconsts)} titles to {target} "
        f"({target.stat().st_size / 1024:.1f} KB)"
    )
    return target


if __name__ == "__main__":
    export_credits_json()
