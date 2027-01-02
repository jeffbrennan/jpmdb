from jpmdb.pipeline.silver.jpmdb_with_imdb import (
    ImdbCandidate,
    _rank_candidates,
    extract_colon_parts,
    normalize_loose,
    normalize_spaced,
    normalize_strict,
)


def test_spaced_vs_strict_normalization() -> None:
    assert normalize_spaced("Dog Man") == "dog man"
    assert normalize_spaced("Dogman") == "dogman"
    assert normalize_strict("Spider Man: Brand New Day") == "spidermanbrandnewday"
    assert normalize_strict("Spider-Man: Brand New Day") == "spidermanbrandnewday"
    assert normalize_strict("Deadpool and Wolverine") == "deadpoolandwolverine"
    assert normalize_strict("Deadpool & Wolverine") == "deadpoolandwolverine"


def test_loose_normalization_strips_articles_and_converts_numerals() -> None:
    assert normalize_loose("The Backrooms") == "backrooms"
    assert normalize_loose("Backrooms") == "backrooms"
    assert normalize_loose("28 Years Later: Bone Temple") == normalize_loose(
        "28 Years Later: The Bone Temple"
    )
    assert normalize_loose("On Becoming Guinea Fowl") == normalize_loose(
        "On Becoming a Guinea Fowl"
    )
    assert normalize_loose("Spinal Tap II: The End Continues") == "spinaltap2endcontinues"
    assert normalize_loose("Mortal Kombat II") == "mortalkombat2"


def test_extract_colon_parts() -> None:
    assert extract_colon_parts("Wake Up Dead Man: A Knives Out Mystery") == [
        "wakeupdeadman",
        "knivesoutmystery",
    ]
    assert extract_colon_parts("Bruce Springsteen: Nebraska Live") == [
        "brucespringsteen",
        "nebraskalive",
    ]


def test_rank_candidates_prefers_voted_movie_over_unvoted_tvmovie() -> None:
    candidates = [
        ImdbCandidate(
            tconst="tt8621270",
            titleType="tvMovie",
            primaryTitle="La Grande Illusion",
            originalTitle="La Grande Illusion",
            startYear=2018,
            numVotes=None,
        ),
        ImdbCandidate(
            tconst="tt0028950",
            titleType="movie",
            primaryTitle="Grand Illusion",
            originalTitle="La grande illusion",
            startYear=1937,
            numVotes=41668,
        ),
    ]
    winner = _rank_candidates(
        candidates, category="movie", title_year=None, watched_year=2026
    )
    assert winner is not None
    assert winner.tconst == "tt0028950"


def test_rank_candidates_respects_explicit_year() -> None:
    candidates = [
        ImdbCandidate(
            tconst="tt0039999",
            titleType="movie",
            primaryTitle="The Fog",
            originalTitle="The Fog",
            startYear=2005,
            numVotes=40000,
        ),
        ImdbCandidate(
            tconst="tt0080749",
            titleType="movie",
            primaryTitle="The Fog",
            originalTitle="The Fog",
            startYear=1980,
            numVotes=94935,
        ),
    ]
    winner = _rank_candidates(
        candidates, category="movie", title_year=2005, watched_year=2026
    )
    assert winner is not None
    assert winner.tconst == "tt0039999"
