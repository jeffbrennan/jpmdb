# [jpmdb](https://jpmdb.jeffbrennan.dev/)

A personalized movie and television database for my friend Juan — tracking 2,011 watches from 2016 through 2026 as an emotional barometer.

## Architecture

- **Data Pipeline (`jpmdb/pipeline/`)**: Managed with `uv`, type-checked with `ty`, linted with `ruff`, and powered by `polars`, `deltalake`, `duckdb`, `numpy`, and `pydantic`.
- **Frontend (`frontend/`)**: Static SvelteKit (Svelte 5) editorial monograph built around five interactive visual plates plus a searchable watch ledger, served via `nginx` in Docker.

## Data Pipeline

Place the latest annual watch list text file in `data/bronze/jp_movies/` (e.g., `2027-01-01_movie_list.txt`), then run:

```bash
# 1. Refresh IMDb title_basics and title_ratings silver Delta tables
uv run python -m jpmdb.pipeline.silver.imdb

# 2. Deterministically parse the raw annual watch list
uv run python -m jpmdb.pipeline.silver.jpmdb

# 3. Match entries to IMDb (overrides -> historical preservation -> multi-tier deterministic -> fuzzy fallback)
uv run python -m jpmdb.pipeline.silver.jpmdb_with_imdb

# 4. (Optional) Review any newly fuzzy-matched entries interactively
uv run python -m jpmdb.pipeline.silver.review_matches

# 5. Publish gold Delta table and DuckDB analytical views
uv run python -m jpmdb.pipeline.gold.jpmdb
uv run python -m jpmdb.pipeline.create_db

# 6. Export Pydantic-validated analytics bundle for the SvelteKit frontend
uv run python -m jpmdb.pipeline.gold.analytics

# 7. Export directors, creators, and cast for the title pop-ups, plus details
#    for the wedding picks listed in jpmdb/pipeline/wedding_picks.json
#    (downloads about 1.1 GB of IMDb data the first time)
uv run python -m jpmdb.pipeline.gold.credits
```

Verified IMDb title overrides live in `jpmdb/pipeline/overrides.json` so edge cases remain reproducible across re-runs.

## Frontend

```bash
cd frontend
npm install
npm run dev      # local dev server on :5173
npm run check    # svelte-check + TypeScript
npm run build    # static production build -> frontend/build/
```

### Plates

1. **Plate I · Chronological Barometer**: All watches in exact order with rolling IQR band, Cleveland LOWESS mood wave, per-year zoom, color lenses (Medium, Release Era, vs IMDb), and scrubbable archival readout.
2. **Plate II · Film vs. Television**: Synchronized annual medium-share ribbon and TV-vs-Film rating gap dumbbell timeline.
3. **Plate III · New vs. Nostalgia**: Annual New Releases vs. Nostalgia (16+ yrs) trajectory, continuous release-age LOWESS curve, and decade-raid matrix.
4. **Plate IV · Against the Crowd**: Juan vs. IMDb parity scatter plot and contrarian extremes list.
5. **Plate V · Genre & Annual Shape**: Genre mean/spread temperature plot with interactive 11-year sparkline and annual rating distribution ridgelines.
6. **Index · Complete Archive**: Searchable, filterable, sortable ledger of every watch with direct IMDb links.

## Quality & Deployment

```bash
# Python checks
uv run pytest
uv run ruff check
uv run ty check

# Docker static deployment
docker compose up -d --build
```
