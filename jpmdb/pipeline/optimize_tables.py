from __future__ import annotations

from deltalake import DeltaTable

from jpmdb.common import GOLD_DIR, SILVER_DIR


def main() -> None:
    all_tables = [
        SILVER_DIR / "imdb" / "title_basics",
        SILVER_DIR / "imdb" / "title_ratings",
        SILVER_DIR / "jpmdb" / "jpmdb_cleaned",
        SILVER_DIR / "jpmdb" / "stg_jpmdb_combined",
        GOLD_DIR / "jpmdb",
    ]

    for tbl in all_tables:
        print("-" * 80)
        print(tbl)
        dt = DeltaTable(tbl.as_posix())
        print(dt.optimize.compact(target_size=1024 * 1024))
        print(
            dt.vacuum(
                retention_hours=0, enforce_retention_duration=False, dry_run=False
            )
        )
        print(dt.history()[-1])


if __name__ == "__main__":
    main()
