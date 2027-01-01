from __future__ import annotations

import time
from typing import Any

import polars as pl
import requests
from bs4 import BeautifulSoup

from jpmdb.common import BRONZE_DIR, GOLD_DIR


def dump_imdb_photo(photo_url: str, tconst: str) -> None:
    path = BRONZE_DIR / "imdb" / "photos" / f"{tconst}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(photo_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    response.raise_for_status()
    path.write_bytes(response.content)


def get_imdb_photo_url(tconst: str, photo_id: str) -> str | None:
    source_url = f"https://www.imdb.com/title/{tconst}/mediaviewer/{photo_id}/"
    response = requests.get(
        source_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30
    )
    soup = BeautifulSoup(response.text, "html.parser")

    for result in soup.find_all("img"):
        image_id = result.get("data-image-id")
        src = result.get("src")
        if isinstance(image_id, str) and image_id.endswith("curr") and isinstance(src, str):
            return src
    return None


def get_imdb_photo_id(tconst: str) -> str | None:
    url = f"https://www.imdb.com/title/{tconst}/"
    response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    soup = BeautifulSoup(response.text, "html.parser")

    for result in soup.find_all("a", class_="ipc-lockup-overlay ipc-focusable"):
        photo_title = result.get("aria-label")
        href = result.get("href")
        if (
            isinstance(photo_title, str)
            and "poster" in photo_title.lower()
            and isinstance(href, str)
            and "/mediaviewer/" in href
        ):
            return href.split("/mediaviewer/")[-1].split("/")[0]
    return None


def scrape_imdb_photo(
    i: int, n_records: int, record: dict[str, Any], existing_records: set[str]
) -> None:
    tconst = record.get("tconst")
    title = record.get("primaryTitle")
    print(f"[{i:04d}/{n_records:04d}] {title}")
    if not isinstance(tconst, str):
        return

    if tconst in existing_records:
        print("photo already exists. skipping")
        print("-" * 40)
        return
    print("scraping photo for", title)
    time.sleep(1)
    photo_id = get_imdb_photo_id(tconst)
    if photo_id is None:
        return

    print("found photo id", photo_id)
    photo_url = get_imdb_photo_url(tconst, photo_id)
    if photo_url is None:
        return

    print("found photo url", photo_url)
    dump_imdb_photo(photo_url, tconst)
    print("-" * 40)


def main() -> None:
    base_df = pl.read_delta(str(GOLD_DIR / "jpmdb"))
    records = base_df.select("tconst", "primaryTitle").to_dicts()
    existing_records = {
        path.stem for path in (BRONZE_DIR / "imdb" / "photos").glob("*.jpg")
    }

    for i, record in enumerate(records, 1):
        try:
            scrape_imdb_photo(i, len(records), record, existing_records)
        except Exception as e:
            print(e)
            continue


if __name__ == "__main__":
    main()
