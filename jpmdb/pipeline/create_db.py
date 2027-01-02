from __future__ import annotations

import duckdb

from jpmdb.common import DATA_DIR


def create_db() -> None:
    db_path = DATA_DIR / "jpmdb.duckdb"
    conn = duckdb.connect(str(db_path))

    tables = [
        ("imdb_title_basics", "silver/imdb/title_basics"),
        ("imdb_title_ratings", "silver/imdb/title_ratings"),
        ("jpmdb_cleaned", "silver/jpmdb/jpmdb_cleaned"),
        ("stg_jpmdb_combined", "silver/jpmdb/stg_jpmdb_combined"),
        ("jpmdb", "gold/jpmdb"),
    ]

    for tbl_name, rel_path in tables:
        full_path = (DATA_DIR / rel_path).as_posix()
        cmd = (
            f"CREATE OR REPLACE VIEW {tbl_name} AS "
            f"SELECT * FROM delta_scan('{full_path}')"
        )
        print(cmd)
        conn.sql(cmd)

    conn.close()


if __name__ == "__main__":
    create_db()
