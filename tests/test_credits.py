from jpmdb.pipeline.gold.credits import CAST_LIMIT, group_credits, parse_role


def _row(name: str, category: str, job: str | None = None, chars: str | None = None):
    return {
        "tconst": "tt1",
        "name": name,
        "category": category,
        "job": job,
        "characters": chars,
    }


def test_parse_role() -> None:
    assert parse_role('["Fay Crocker"]') == "Fay Crocker"
    assert parse_role('["A","B","C"]') == "A / B"
    assert parse_role(None) is None
    assert parse_role("not json") is None


def test_group_credits_sorts_people_into_roles() -> None:
    rows = [
        _row("Star", "actor", chars='["Hero"]'),
        _row("Star", "actor", chars='["Hero again"]'),
        _row("Boss", "director"),
        _row("Maker", "writer", job="created for television by"),
        _row("Source", "writer", job="Batman created by"),
        *[_row(f"Extra {i}", "actress") for i in range(10)],
    ]
    credits = group_credits(rows)["tt1"]
    assert credits.directors == ["Boss"]
    assert credits.creators == ["Maker"]
    assert len(credits.cast) == CAST_LIMIT
    assert credits.cast[0].role == "Hero"
