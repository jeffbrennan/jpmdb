from __future__ import annotations

import datetime
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jellyfish
import polars as pl
import unidecode
from pydantic import BaseModel
from rapidfuzz import fuzz

from jpmdb.common import OVERRIDES_PATH, SILVER_DIR, timeit

ROMAN_CONVERSION = {
    "ii": "2",
    "iii": "3",
    "iv": "4",
    "v": "5",
    "vi": "6",
    "vii": "7",
    "viii": "8",
    "ix": "9",
    "x": "10",
}

NUMBER_CONVERSION = {
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}

ALLOWED_TYPES_BY_CATEGORY: dict[str, dict[str, int]] = {
    "tv": {"tvSeries": 0, "tvMiniSeries": 1},
    "miniseries": {"tvMiniSeries": 0, "tvSeries": 1},
    "short": {"short": 0, "tvShort": 1, "video": 2},
    "movie": {
        "movie": 0,
        "tvMovie": 1,
        "tvSpecial": 1,
        "video": 2,
        "tvMiniSeries": 3,
        "tvSeries": 4,
    },
}

ALL_ALLOWED_IMDB_TYPES = [
    "movie",
    "tvSeries",
    "tvMovie",
    "tvMiniSeries",
    "tvSpecial",
    "short",
    "tvShort",
    "video",
]


class WatchRow(BaseModel):
    watched_id: str
    watched_year: int
    title_original: str
    title: str
    title_year: int | None
    category: str
    title_spaced: str
    title_normalized: str
    title_loose: str


class ImdbCandidate(BaseModel):
    tconst: str
    titleType: str
    primaryTitle: str | None
    originalTitle: str | None
    startYear: int | None
    numVotes: int | None
    averageRating: float | None = None


def normalize_spaced(title: str | None) -> str:
    if not title:
        return ""
    s = unidecode.unidecode(title).lower()
    s = s.replace("&", " and ")
    s = re.sub(r"['’]", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def normalize_strict(title: str | None) -> str:
    if not title:
        return ""
    s = unidecode.unidecode(title).lower()
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def normalize_loose(title: str | None) -> str:
    if not title:
        return ""
    s = unidecode.unidecode(title).lower()
    s = s.replace("&", " and ")
    s = re.sub(r":\s*chapter\s+", " ", s)
    s = re.sub(r"['’]", "", s)
    s = re.sub(r"[^a-z0-9\s]+", " ", s)
    tokens = [tok for tok in s.split() if tok not in {"the", "a", "an"}]
    if not tokens:
        tokens = s.split()
    converted = [
        ROMAN_CONVERSION.get(tok, NUMBER_CONVERSION.get(tok, tok)) for tok in tokens
    ]
    return "".join(converted)


def extract_colon_parts(title: str) -> list[str]:
    if ":" not in title:
        return []
    left, right = title.split(":", 1)
    parts: list[str] = []
    for piece in (left.strip(), right.strip()):
        norm = normalize_loose(piece)
        if len(norm) >= 8:
            parts.append(norm)
    return parts


def load_overrides(path: Path | None = None) -> dict[str, str]:
    overrides_file = path or OVERRIDES_PATH
    if not overrides_file.exists():
        return {}
    raw = json.loads(overrides_file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {overrides_file}")
    return {str(k): str(v) for k, v in raw.items()}


def add_phonetic_similarity(
    df: pl.DataFrame,
    similarity_func: Callable[[str], str],
    similarity_name: str,
    col1: str,
    col2: str,
) -> pl.DataFrame:
    return (
        df.with_columns(
            pl.col(col1)
            .map_elements(
                lambda t: similarity_func(t).replace(" ", ""),
                return_dtype=pl.String,
                returns_scalar=True,
            )
            .alias(f"{col1}_{similarity_name}"),
            pl.col(col2)
            .map_elements(
                lambda t: similarity_func(t).replace(" ", ""),
                return_dtype=pl.String,
                returns_scalar=True,
            )
            .alias(f"{col2}_{similarity_name}"),
        )
        .with_columns(
            pl.struct(f"{col1}_{similarity_name}", f"{col2}_{similarity_name}").alias(
                f"{similarity_name}_struct"
            )
        )
        .with_columns(
            pl.col(f"{similarity_name}_struct")
            .map_elements(
                lambda t: fuzz.ratio(
                    t[f"{col1}_{similarity_name}"],
                    t[f"{col2}_{similarity_name}"],
                ),
                return_dtype=pl.Float32,
                returns_scalar=True,
            )
            .alias(f"{similarity_name}_similarity")
        )
    )


def fuzzy_match_record(
    record: WatchRow,
    imdb_candidates: pl.DataFrame,
    similarity_threshold: float = 84.0,
) -> list[dict[str, Any]]:
    target = record.title_loose
    allowed_types = list(ALLOWED_TYPES_BY_CATEGORY[record.category].keys())

    subset = imdb_candidates.filter(pl.col("titleType").is_in(allowed_types))
    if record.title_year is not None:
        subset = subset.filter(
            pl.col("startYear").is_not_null()
            & ((pl.col("startYear").cast(pl.Int32) - record.title_year).abs() <= 1)
        )
    else:
        subset = subset.filter(
            pl.col("startYear").is_null()
            | (pl.col("startYear").cast(pl.Int32) <= record.watched_year + 1)
        )

    min_len = max(1, int(len(target) * 0.6))
    max_len = int(len(target) * 1.5) + 4
    subset = subset.filter(
        pl.col("primary_loose").str.len_chars().is_between(min_len, max_len)
    )
    if record.category != "short":
        subset = subset.filter(pl.col("numVotes").fill_null(0) >= 50)

    if subset.height == 0:
        return []

    scored = (
        subset.with_columns(
            pl.col("primary_loose")
            .map_elements(
                lambda t: fuzz.ratio(t, target),
                return_dtype=pl.Float32,
                returns_scalar=True,
            )
            .alias("similarity")
        )
        .filter(pl.col("similarity") >= similarity_threshold - 10)
        .with_columns(pl.lit(target).alias("jpmdb_title_loose"))
    )
    if scored.height == 0:
        return []

    scored = add_phonetic_similarity(
        scored, jellyfish.metaphone, "metaphone", "primary_loose", "jpmdb_title_loose"
    )
    scored = add_phonetic_similarity(
        scored, jellyfish.nysiis, "nysiis", "primary_loose", "jpmdb_title_loose"
    )

    scored = (
        scored.with_columns(
            (
                pl.col("similarity") * 0.6
                + pl.col("metaphone_similarity") * 0.2
                + pl.col("nysiis_similarity") * 0.2
            ).alias("overall_similarity")
        )
        .filter(pl.col("overall_similarity") >= similarity_threshold)
        .sort(
            ["overall_similarity", "numVotes"],
            descending=[True, True],
            nulls_last=True,
        )
        .limit(5)
    )
    return scored.to_dicts()


@timeit
def prep_base_dataframes() -> tuple[pl.DataFrame, pl.DataFrame, set[str]]:
    jpmdb_silver = (
        pl.read_delta(str(SILVER_DIR / "jpmdb" / "jpmdb_cleaned"))
        .with_columns(
            pl.col("title")
            .map_elements(normalize_spaced, return_dtype=pl.String, returns_scalar=True)
            .alias("title_spaced"),
            pl.col("title")
            .map_elements(normalize_strict, return_dtype=pl.String, returns_scalar=True)
            .alias("title_normalized"),
            pl.col("title")
            .map_elements(normalize_loose, return_dtype=pl.String, returns_scalar=True)
            .alias("title_loose"),
            pl.concat_str(
                [
                    pl.col("watched_year").cast(pl.String),
                    pl.lit("_"),
                    pl.col("watched_order").cast(pl.String).str.zfill(3),
                ]
            ).alias("watched_id"),
        )
        .sort("watched_id")
    )

    imdb_ratings = pl.read_delta(str(SILVER_DIR / "imdb" / "title_ratings"))
    imdb_all = pl.read_delta(str(SILVER_DIR / "imdb" / "title_basics"))
    all_valid_tconsts = set(imdb_all["tconst"].to_list())

    imdb_basics = (
        imdb_all.filter(pl.col("titleType").is_in(ALL_ALLOWED_IMDB_TYPES))
        .join(imdb_ratings, on="tconst", how="left")
        .select(
            "tconst",
            "titleType",
            "primaryTitle",
            "originalTitle",
            "startYear",
            "numVotes",
            "averageRating",
        )
    )
    return jpmdb_silver, imdb_basics, all_valid_tconsts


def load_historical_verified_matches(valid_tconsts: set[str]) -> dict[tuple[str, str], str]:
    stg_path = SILVER_DIR / "jpmdb" / "stg_jpmdb_combined"
    if not stg_path.exists():
        return {}
    stg = pl.read_delta(str(stg_path))
    verified = stg.filter(
        pl.col("manually_approved").fill_null(False) & pl.col("tconst").is_not_null()
    ).select("watched_id", "title_original", "tconst")
    return {
        (row["watched_id"], row["title_original"]): row["tconst"]
        for row in verified.to_dicts()
        if row["tconst"] in valid_tconsts
    }


def _rank_candidates(
    candidates: list[ImdbCandidate],
    category: str,
    title_year: int | None,
    watched_year: int,
) -> ImdbCandidate | None:
    type_priority = ALLOWED_TYPES_BY_CATEGORY[category]
    unique_cands = {c.tconst: c for c in candidates if c.titleType in type_priority}
    filtered = list(unique_cands.values())
    if not filtered:
        return None

    if title_year is not None:
        exact_yr = [c for c in filtered if c.startYear == title_year]
        if exact_yr:
            filtered = exact_yr
        else:
            near_yr = [
                c
                for c in filtered
                if c.startYear is not None and abs(c.startYear - title_year) <= 1
            ]
            if not near_yr:
                return None
            filtered = near_yr
    else:
        valid_yr = [
            c
            for c in filtered
            if c.startYear is not None and c.startYear <= watched_year + 1
        ]
        if valid_yr:
            filtered = valid_yr

    def sort_key(c: ImdbCandidate) -> tuple[int, int, int, int, str]:
        yr_penalty = 0
        if title_year is not None and c.startYear != title_year:
            yr_penalty = 1
        elif c.startYear is None or c.startYear > watched_year:
            yr_penalty = 1
        has_votes_penalty = 0 if (c.numVotes or 0) > 0 else 1
        t_prio = type_priority.get(c.titleType, 99)
        votes = c.numVotes or 0
        return (yr_penalty, has_votes_penalty, t_prio, -votes, c.tconst)

    filtered.sort(key=sort_key)
    return filtered[0]


@timeit
def match_records_deterministically(
    jpmdb_silver: pl.DataFrame,
    imdb_basics: pl.DataFrame,
    all_valid_tconsts: set[str] | None = None,
    *,
    preserve_historical: bool = True,
    use_fuzzy_fallback: bool = True,
) -> pl.DataFrame:
    overrides = load_overrides()
    valid_tconsts = all_valid_tconsts or set(imdb_basics["tconst"].to_list())
    historical = (
        load_historical_verified_matches(valid_tconsts) if preserve_historical else {}
    )

    records = [WatchRow(**row) for row in jpmdb_silver.to_dicts()]
    needs_match: list[WatchRow] = []
    matched_tconst: dict[str, tuple[str | None, str, bool]] = {}

    for rec in records:
        if rec.watched_id in overrides:
            matched_tconst[rec.watched_id] = (
                overrides[rec.watched_id],
                "override",
                True,
            )
        elif (rec.watched_id, rec.title_original) in historical:
            matched_tconst[rec.watched_id] = (
                historical[(rec.watched_id, rec.title_original)],
                "historical_verified",
                True,
            )
        else:
            needs_match.append(rec)

    if needs_match:
        target_spaced = {r.title_spaced for r in needs_match}
        target_strict = {r.title_normalized for r in needs_match}
        target_loose = {r.title_loose for r in needs_match}
        for r in needs_match:
            target_loose.update(extract_colon_parts(r.title))

        imdb_indexed = imdb_basics.with_columns(
            pl.col("primaryTitle")
            .map_elements(normalize_spaced, return_dtype=pl.String, returns_scalar=True)
            .alias("primary_spaced"),
            pl.col("originalTitle")
            .map_elements(normalize_spaced, return_dtype=pl.String, returns_scalar=True)
            .alias("original_spaced"),
            pl.col("primaryTitle")
            .map_elements(normalize_strict, return_dtype=pl.String, returns_scalar=True)
            .alias("primary_strict"),
            pl.col("originalTitle")
            .map_elements(normalize_strict, return_dtype=pl.String, returns_scalar=True)
            .alias("original_strict"),
        )

        # Tier 1a (spaced) & Tier 1b (space-collapsed), pooling primaryTitle + originalTitle
        tier1_df = imdb_indexed.filter(
            pl.col("primary_spaced").is_in(target_spaced)
            | pl.col("original_spaced").is_in(target_spaced)
            | pl.col("primary_strict").is_in(target_strict)
            | pl.col("original_strict").is_in(target_strict)
        )
        spaced_map: dict[str, list[ImdbCandidate]] = {}
        strict_map: dict[str, list[ImdbCandidate]] = {}
        for row in tier1_df.to_dicts():
            cand = ImdbCandidate(**row)
            spaced_map.setdefault(row["primary_spaced"], []).append(cand)
            if row["original_spaced"] != row["primary_spaced"]:
                spaced_map.setdefault(row["original_spaced"], []).append(cand)
            strict_map.setdefault(row["primary_strict"], []).append(cand)
            if row["original_strict"] != row["primary_strict"]:
                strict_map.setdefault(row["original_strict"], []).append(cand)

        # Tier 2 (loose: articles stripped, roman numerals/number words, colon parts)
        imdb_loose = imdb_basics.filter(
            pl.col("numVotes").fill_null(0) >= 10
        ).with_columns(
            pl.col("primaryTitle")
            .map_elements(normalize_loose, return_dtype=pl.String, returns_scalar=True)
            .alias("primary_loose"),
            pl.col("originalTitle")
            .map_elements(normalize_loose, return_dtype=pl.String, returns_scalar=True)
            .alias("original_loose"),
        )
        loose_subset = imdb_loose.filter(
            pl.col("primary_loose").is_in(target_loose)
            | pl.col("original_loose").is_in(target_loose)
        )
        loose_map: dict[str, list[ImdbCandidate]] = {}
        for row in loose_subset.to_dicts():
            cand = ImdbCandidate(**row)
            loose_map.setdefault(row["primary_loose"], []).append(cand)
            if row["original_loose"] != row["primary_loose"]:
                loose_map.setdefault(row["original_loose"], []).append(cand)

        tier3_unmatched: list[WatchRow] = []
        for rec in needs_match:
            best_spaced = _rank_candidates(
                spaced_map.get(rec.title_spaced, []),
                rec.category,
                rec.title_year,
                rec.watched_year,
            )
            best_strict = _rank_candidates(
                strict_map.get(rec.title_normalized, []),
                rec.category,
                rec.title_year,
                rec.watched_year,
            )
            best_loose = _rank_candidates(
                loose_map.get(rec.title_loose, []),
                rec.category,
                rec.title_year,
                rec.watched_year,
            )

            # Prefer exact spaced match unless it has <500 votes and loose match has >=10x votes & >=1000 votes
            if best_spaced is not None:
                spaced_votes = best_spaced.numVotes or 0
                loose_votes = (best_loose.numVotes or 0) if best_loose else 0
                if (
                    best_loose is not None
                    and spaced_votes < 500
                    and loose_votes >= max(1000, spaced_votes * 10)
                ):
                    matched_tconst[rec.watched_id] = (
                        best_loose.tconst,
                        "normalized_deterministic",
                        False,
                    )
                else:
                    matched_tconst[rec.watched_id] = (
                        best_spaced.tconst,
                        "exact_spaced",
                        False,
                    )
                continue

            if best_strict is not None:
                matched_tconst[rec.watched_id] = (
                    best_strict.tconst,
                    "exact_strict",
                    False,
                )
                continue

            if best_loose is not None:
                matched_tconst[rec.watched_id] = (
                    best_loose.tconst,
                    "normalized_deterministic",
                    False,
                )
                continue

            tier3_unmatched.append(rec)

        # Tier 3a: High-confidence full-title fuzzy match before colon-part fallback
        still_unmatched: list[WatchRow] = []
        if tier3_unmatched and use_fuzzy_fallback:
            for rec in tier3_unmatched:
                fuzzy_hits = fuzzy_match_record(rec, imdb_loose)
                if fuzzy_hits:
                    matched_tconst[rec.watched_id] = (
                        str(fuzzy_hits[0]["tconst"]),
                        "fuzzy",
                        False,
                    )
                else:
                    still_unmatched.append(rec)
        else:
            still_unmatched = tier3_unmatched

        # Tier 3b: Deterministic colon subtitle/prefix fallback
        for rec in still_unmatched:
            colon_cands: list[ImdbCandidate] = []
            for part in extract_colon_parts(rec.title):
                colon_cands.extend(loose_map.get(part, []))
            best_colon = _rank_candidates(
                colon_cands, rec.category, rec.title_year, rec.watched_year
            )
            if best_colon is not None:
                matched_tconst[rec.watched_id] = (
                    best_colon.tconst,
                    "subtitle_deterministic",
                    False,
                )
            else:
                matched_tconst[rec.watched_id] = (None, "unmatched", False)

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    match_rows = [
        {
            "watched_id": wid,
            "tconst": tconst,
            "match_tier": tier,
            "last_updated": now_utc,
            "manually_reviewed_at": now_utc if approved else None,
            "manually_approved": True if approved else None,
        }
        for wid, (tconst, tier, approved) in matched_tconst.items()
    ]
    match_df = pl.DataFrame(
        match_rows,
        schema={
            "watched_id": pl.String(),
            "tconst": pl.String(),
            "match_tier": pl.String(),
            "last_updated": pl.Datetime(time_zone="UTC"),
            "manually_reviewed_at": pl.Datetime(time_zone="UTC"),
            "manually_approved": pl.Boolean(),
        },
    )

    final_df = (
        jpmdb_silver.drop("title_spaced", "title_loose")
        .join(match_df, on="watched_id", how="left")
        .sort("watched_id")
    )
    assert final_df.height == jpmdb_silver.height
    return final_df


def main() -> None:
    jpmdb_silver, imdb_basics, all_valid_tconsts = prep_base_dataframes()
    final_df = match_records_deterministically(
        jpmdb_silver, imdb_basics, all_valid_tconsts
    )

    summary = final_df.group_by("match_tier").len().sort("len", descending=True)
    print(summary)

    out_path = SILVER_DIR / "jpmdb" / "stg_jpmdb_combined"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.write_delta(
        out_path,
        mode="overwrite",
        delta_write_options={"schema_mode": "overwrite"},
    )


if __name__ == "__main__":
    main()
