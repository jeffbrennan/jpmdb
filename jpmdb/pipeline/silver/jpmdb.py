from __future__ import annotations

import datetime
import re
from enum import StrEnum, auto
from pathlib import Path

import polars as pl
from pydantic import BaseModel, Field

from jpmdb.common import BRONZE_DIR, SILVER_DIR

CURRENT_YEAR = datetime.datetime.now().year

NUMBER_PREFIX_RE = re.compile(r"^\d+\.\s+")
RATING_RE = re.compile(r"(?:\(\s*(\d*\.?\d+)\s*/\s*10\s*\)?|:\s*(\d*\.?\d+)\s*/\s*10)\s*$")
SHORT_TAG_RE = re.compile(r"\[[^\]]*short[^\]]*\]", re.IGNORECASE)
MINISERIES_RE = re.compile(r"\bmini\s*series\b", re.IGNORECASE)
SEASON_RE = re.compile(r"\b(?:season|series)\s+(\d+)\b", re.IGNORECASE)
EPISODE_RE = re.compile(r"\bepisode\b", re.IGNORECASE)
YEAR_TAG_RE = re.compile(r"(?:\[[^\]]*?(\d{4})[^\]]*\]|\((\d{4})\)|:\s*(\d{4})\b)")

JPMDB_SILVER_SCHEMA: dict[str, pl.DataType] = {
    "watched_year": pl.Int64(),
    "watched_order": pl.Int64(),
    "title_original": pl.String(),
    "title": pl.String(),
    "title_year": pl.Int64(),
    "category": pl.String(),
    "season": pl.Int64(),
    "sequel": pl.Int64(),
    "rating": pl.Float64(),
}


class JPMDBCategory(StrEnum):
    tv = auto()
    short = auto()
    miniseries = auto()
    movie = auto()


class ParsedLine(BaseModel):
    title_original: str
    title: str
    title_year: int | None = Field(default=None, le=CURRENT_YEAR + 1, ge=1900)
    category: JPMDBCategory
    season: int | None = Field(default=None, ge=1, le=100)
    sequel: int | None = Field(default=None, ge=1, le=100)
    rating: float = Field(le=10, ge=0)


class JPMDBRecord(ParsedLine):
    watched_year: int = Field(le=CURRENT_YEAR + 1, ge=2015)
    watched_order: int = Field(ge=1)


def strip_list_prefix(line: str) -> str:
    return NUMBER_PREFIX_RE.sub("", line.strip())


def parse_sequel(line: str) -> int | None:
    word_numbers = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }
    roman_numerals = {
        "II": 2,
        "III": 3,
        "IV": 4,
        "V": 5,
        "VI": 6,
        "VII": 7,
        "VIII": 8,
        "IX": 9,
        "X": 10,
    }
    sequel: int | None = None
    line_lower = line.lower()

    sequel_match = re.search(r"\b(?:part|volume|chapter)\s+(\d+)\b", line_lower)
    if sequel_match:
        sequel = int(sequel_match.group(1))

    if sequel is None:
        remaining_sequel_match = re.search(r"\b(\d+)$", line_lower.strip())
        if remaining_sequel_match:
            sequel = int(remaining_sequel_match.group(1))

    if sequel is None:
        for numeral, value in roman_numerals.items():
            if re.search(rf"(?<![/\w]){numeral}(?![/\w])", line):
                sequel = value
                break

    if sequel is None:
        for key, value in word_numbers.items():
            if re.search(rf"\b{key}\b", line_lower):
                sequel = value
                break

    if sequel is not None and sequel > 100:
        sequel = None

    return sequel


def parse_line(line: str) -> ParsedLine:
    line_clean = strip_list_prefix(line)
    line_lower = line_clean.lower()

    rating_match = RATING_RE.search(line_clean)
    if rating_match is None:
        raise ValueError(f"Could not parse rating from line: {line!r}")

    rating_str = rating_match.group(1) or rating_match.group(2)
    rating = float(rating_str)
    content_before_rating = line_clean[: rating_match.start()].strip()

    season: int | None = None
    if SHORT_TAG_RE.search(content_before_rating):
        category = JPMDBCategory.short
    elif MINISERIES_RE.search(content_before_rating):
        category = JPMDBCategory.miniseries
    elif (
        SEASON_RE.search(content_before_rating)
        or EPISODE_RE.search(content_before_rating)
        or re.search(r"\bseasons\s+\d+", content_before_rating, re.IGNORECASE)
    ):
        category = JPMDBCategory.tv
        season_match = SEASON_RE.search(content_before_rating)
        if season_match:
            season = int(season_match.group(1))
    else:
        category = JPMDBCategory.movie

    title_year: int | None = None
    year_match = YEAR_TAG_RE.search(content_before_rating)
    if year_match:
        year_candidate = int(
            year_match.group(1) or year_match.group(2) or year_match.group(3)
        )
        if 1900 <= year_candidate <= CURRENT_YEAR + 1:
            title_year = year_candidate

    # Strip bracketed metadata, miniseries/season/series/episode suffixes, and parenthetical year
    title = content_before_rating
    title = re.sub(r"\s*\[[^\]]*\]", "", title)
    title = re.sub(r"\s*\(\d{4}\)\s*$", "", title)
    title = re.sub(
        r":?\s*\b(?:complete\s+)?mini\s*series\b.*$", "", title, flags=re.IGNORECASE
    )
    title = re.sub(r":?\s*\bseasons?\s+\d+.*$", "", title, flags=re.IGNORECASE)
    title = re.sub(r":?\s*\bseries\s+\d+.*$", "", title, flags=re.IGNORECASE)
    title = re.sub(
        r"(?::?\s*\bepisode\s+\d+|:\s*\d+\s+episodes?)\b.*$",
        "",
        title,
        flags=re.IGNORECASE,
    )
    title = title.strip().removesuffix(":").removesuffix(".").strip()

    sequel = parse_sequel(content_before_rating)
    if sequel is None:
        sequel = parse_sequel(title)

    if sequel is not None and season is not None and "part" not in line_lower:
        sequel = None

    return ParsedLine(
        title=title,
        title_original=line_clean,
        title_year=title_year,
        category=category,
        season=season,
        sequel=sequel,
        rating=rating,
    )


def get_latest_movie_list(in_file_dir: Path | None = None) -> Path:
    directory = in_file_dir or (BRONZE_DIR / "jp_movies")
    txt_files = sorted(directory.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in {directory}")
    # Sort by filename date prefix (YYYY-MM-DD_movie_list.txt) with mtime tie-breaker
    return max(txt_files, key=lambda p: (p.name, p.stat().st_mtime))


def parse_jpmdb(input_file: Path | None = None) -> list[JPMDBRecord]:
    latest_file = input_file or get_latest_movie_list()
    raw_lines = latest_file.read_text(encoding="utf-8").splitlines()

    watched_year = 0
    order_in_year: dict[int, int] = {}
    all_records: list[JPMDBRecord] = []

    for line_num, raw_line in enumerate(raw_lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        # A line without a /10 rating is either a section header (with a 4-digit year)
        # or a trailing placeholder (e.g., bare "1" under a new year header).
        if RATING_RE.search(stripped) is None:
            year_match = re.search(r"\b(20\d{2})\b", stripped)
            if year_match:
                watched_year = int(year_match.group(1))
                order_in_year.setdefault(watched_year, 0)
            continue

        if watched_year == 0:
            raise ValueError(
                f"Encountered rated entry on line {line_num} before any year header: {raw_line!r}"
            )

        order_in_year[watched_year] = order_in_year.get(watched_year, 0) + 1
        parsed_line = parse_line(stripped)
        all_records.append(
            JPMDBRecord(
                watched_order=order_in_year[watched_year],
                watched_year=watched_year,
                title_original=parsed_line.title_original,
                title=parsed_line.title,
                title_year=parsed_line.title_year,
                category=parsed_line.category,
                season=parsed_line.season,
                sequel=parsed_line.sequel,
                rating=parsed_line.rating,
            )
        )

    return all_records


def validate_jpmdb(records: list[JPMDBRecord]) -> pl.DataFrame:
    df = (
        pl.DataFrame(
            [record.model_dump() for record in records],
            schema=JPMDB_SILVER_SCHEMA,
        )
        .with_columns(
            pl.first()
            .cum_count()
            .alias("watched_order_calc")
            .over(partition_by="watched_year", order_by="watched_order")
        )
        .drop("watched_order")
        .rename({"watched_order_calc": "watched_order"})
        .select(
            "watched_year",
            "watched_order",
            "title_original",
            "title",
            "title_year",
            "category",
            "season",
            "sequel",
            "rating",
        )
    )

    check_min_watch_order = (
        df.group_by("watched_year")
        .agg(pl.col("watched_order").min().alias("min_order"))
        .filter(pl.col("min_order") != 1)
    )
    if check_min_watch_order.height > 0:
        raise ValueError("Minimum watched order is not 1 for some years")

    check_rating = df.filter((pl.col("rating") < 0) | (pl.col("rating") > 10))
    if check_rating.height > 0:
        raise ValueError("Rating is not between 0 and 10 for some records")

    check_no_year_gaps = (
        df.select(pl.col("watched_year").unique())
        .sort("watched_year")
        .with_columns(pl.col("watched_year").diff().alias("year_diff"))
        .filter(pl.col("year_diff") != 1)
    )
    if check_no_year_gaps.height > 0:
        print(check_no_year_gaps.head())
        raise ValueError("There are gaps in the watched years")

    check_no_titles_end_with_special_char = df.filter(
        pl.col("title").str.ends_with(":")
    )
    if check_no_titles_end_with_special_char.height > 0:
        print(check_no_titles_end_with_special_char.head())
        raise ValueError("There are titles that end with a special character")

    check_no_dupes = (
        df.group_by("watched_year", "title_year", "title", "season", "sequel")
        .agg(pl.col("rating").count().alias("count"))
        .filter(pl.col("count") > 1)
    )
    if check_no_dupes.height > 0:
        print(check_no_dupes.head())
        raise ValueError("There are duplicate titles")

    check_no_series_identifiers_in_title = df.filter(
        pl.col("title").str.contains(r" (?i)season \d+")
        | pl.col("title").str.contains(r" (?i)episode \d+")
        | pl.col("title").str.contains(r" (?i)series \d+")
    )
    if check_no_series_identifiers_in_title.height > 0:
        print(check_no_series_identifiers_in_title.head())
        raise ValueError("There are series identifiers in the title")

    return df


def write_jpmdb(df: pl.DataFrame) -> None:
    out_file_dir = SILVER_DIR / "jpmdb" / "jpmdb_cleaned"
    out_file_dir.parent.mkdir(parents=True, exist_ok=True)
    df.write_delta(
        out_file_dir,
        mode="overwrite",
        delta_write_options={"schema_mode": "overwrite"},
    )


def main() -> None:
    records = parse_jpmdb()
    df = validate_jpmdb(records)
    print(f"Parsed {df.height} records across {df['watched_year'].n_unique()} years")
    print(df.group_by("watched_year").len().sort("watched_year"))
    write_jpmdb(df)


if __name__ == "__main__":
    main()
