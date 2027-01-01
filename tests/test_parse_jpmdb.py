from pathlib import Path

from jpmdb.pipeline.silver.jpmdb import (
    JPMDBCategory,
    ParsedLine,
    parse_jpmdb,
    parse_line,
)


def test_sequel_parsing() -> None:
    line = "Danger 5: Season 1 (8/10)"
    result = parse_line(line)

    expected = ParsedLine(
        title_original="Danger 5: Season 1 (8/10)",
        title="Danger 5",
        title_year=None,
        category=JPMDBCategory.tv,
        season=1,
        sequel=None,
        rating=8.0,
    )

    assert result == expected


def test_movie_with_sequel() -> None:
    result = parse_line("How To Train Your Dragon 2 (8.6/10)")

    expected = ParsedLine(
        title_original="How To Train Your Dragon 2 (8.6/10)",
        title="How To Train Your Dragon 2",
        title_year=None,
        category=JPMDBCategory.movie,
        season=None,
        sequel=2,
        rating=8.6,
    )

    assert result == expected


def test_tv_with_season_and_part() -> None:
    result = parse_line("The Way of the Househusband: Season 1 - Part 2 (8/10)")

    expected = ParsedLine(
        title_original="The Way of the Househusband: Season 1 - Part 2 (8/10)",
        title="The Way of the Househusband",
        title_year=None,
        category=JPMDBCategory.tv,
        season=1,
        sequel=2,
        rating=8.0,
    )

    assert result == expected


def test_tv_with_series_in_name() -> None:
    result = parse_line("X-Men - The Animated Series: season 1 (6.1/10)")

    expected = ParsedLine(
        title_original="X-Men - The Animated Series: season 1 (6.1/10)",
        title="X-Men - The Animated Series",
        title_year=None,
        category=JPMDBCategory.tv,
        season=1,
        sequel=None,
        rating=6.1,
    )

    assert result == expected


def test_miniseries() -> None:
    result = parse_line("Show Me A Hero: Complete Mini Series (9.7/10)")

    expected = ParsedLine(
        title_original="Show Me A Hero: Complete Mini Series (9.7/10)",
        title="Show Me A Hero",
        title_year=None,
        category=JPMDBCategory.miniseries,
        season=None,
        sequel=None,
        rating=9.7,
    )

    assert result == expected


def test_numbered_prefix_and_leading_decimal_rating() -> None:
    result = parse_line("154. V/H/S: Mixtape (.8/10)")

    assert result == ParsedLine(
        title_original="V/H/S: Mixtape (.8/10)",
        title="V/H/S: Mixtape",
        title_year=None,
        category=JPMDBCategory.movie,
        season=None,
        sequel=None,
        rating=0.8,
    )


def test_british_series_and_year_bracket() -> None:
    series = parse_line("189. Year of the Rabbit: Series 1 (6.8/10)")
    assert series.category == JPMDBCategory.tv
    assert series.season == 1
    assert series.title == "Year of the Rabbit"

    year_bracket = parse_line("79. Mortal Kombat II [2026] (4.8/10)")
    assert year_bracket.title == "Mortal Kombat II"
    assert year_bracket.title_year == 2026
    assert year_bracket.sequel == 2


def test_short_film_vs_word_short_in_title() -> None:
    big_short = parse_line("5. The Big Short (9.4/10)")
    assert big_short.category == JPMDBCategory.movie
    assert big_short.title == "The Big Short"

    short_film = parse_line("99. Blush [Animated short] (8/10)")
    assert short_film.category == JPMDBCategory.short
    assert short_film.title == "Blush"

    short_with_year = parse_line("72. Bao [Animated Short - 2018] (9.5/10)")
    assert short_with_year.category == JPMDBCategory.short
    assert short_with_year.title == "Bao"
    assert short_with_year.title_year == 2018


def test_unclosed_rating_and_parenthetical_year() -> None:
    unclosed = parse_line("24. Rhys Darby: Night! (7.1/10")
    assert unclosed.title == "Rhys Darby: Night!"
    assert unclosed.rating == 7.1

    halloween = parse_line("119. Halloween (2018): 8.9/10")
    assert halloween.title == "Halloween"
    assert halloween.title_year == 2018
    assert halloween.rating == 8.9


def test_trailing_empty_year_section_is_ignored(tmp_path: Path) -> None:
    sample = tmp_path / "2027-01-01_movie_list.txt"
    sample.write_text(
        "\n".join(
            [
                "Movies and TV: 2026",
                "",
                "1. Project Hail Mary (8.8/10)",
                "2. Werwulf (4.9/10)",
                "",
                "Movies and TV 2027:",
                "",
                "1",
            ]
        ),
        encoding="utf-8",
    )
    records = parse_jpmdb(sample)
    assert len(records) == 2
    assert [r.watched_year for r in records] == [2026, 2026]
    assert [r.watched_order for r in records] == [1, 2]
