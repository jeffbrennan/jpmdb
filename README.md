# [jpmdb](https://jpmdb.jeffbrennan.dev/)

A personalized movie and television database for my friend Juan — tracking 2,011 watches from 2016 through 2026 as an emotional barometer.

## Architecture

- **Data Pipeline (`jpmdb/pipeline/`)**: Managed with `uv`, type-checked with `ty`, linted with `ruff`, and powered by `polars`, `deltalake`, `duckdb`, `numpy`, and `pydantic`.
- **Frontend (`frontend/`)**: Static SvelteKit (Svelte 5) year-in-review built from animated SVG scenes plus a searchable watch ledger, served via `nginx` in Docker.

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

### Scenes

Every watch is a popcorn kernel: golden at 9 and up, burnt under 5. Headlines and the wedding picks are hand-written for 2026 and need a fresh pass each year; every figure is computed from the bundle.

1. **Clapperboard and popcorn bucket**: the clap sets off the popcorn, one kernel per watch, tappable, and sortable into a score histogram.
2. **Everything you watched**: every watch in order with the mood wave and the best and worst ten-in-a-row. Any year can be selected.
3. **Lowest rated year**: yearly average and middle half of scores.
4. **Genres**: this year's range against the usual average. Tapping a genre opens its stats, yearly average, and every title from the year, and each title opens its own details.
5. **Horror**: a ghost per horror watch, plus the yearly horror average.
6. **Old vs. new**: yearly averages for 16+ year old titles and new releases, and the best old finds.
7. **TV**: shows watched per year. Tapping a year lists its shows.
8. **vs. IMDb**: the five biggest gaps in each direction.
9. **Top five**: original SVG posters, keyed by IMDb id in `TopFive.svelte`.
10. **The whole list**: searchable (title, director, cast, genre, year), filterable, sortable ledger. Each row has an icon for its most telling genre (`genres.ts`). Tapping one opens its director, cast, ratings, and related watches.
11. **Wedding invite**: a sealed envelope with five unlogged movies about happy couples and a countdown to the ceremony (time set in `Countdown.svelte`).

## Quality & Deployment

```bash
# Python checks
uv run pytest
uv run ruff check
uv run ty check

# Build and run the production image locally
docker build -f Dockerfile-frontend -t jpmdb . && docker run --rm -p 8080:80 jpmdb
```

Merging to `main` deploys to [jpmdb.jeffbrennan.dev](https://jpmdb.jeffbrennan.dev). `.github/workflows/deploy.yml` runs the checks, pushes an image to GHCR, then runs `scripts/deploy.sh` on the VPS, where Traefik serves it. Other branches are checked and built but not published.

It needs four repository secrets: `VPS_HOST`, `VPS_USER`, `VPS_SSH_KEY` and `VPS_HOST_KEY`. To redeploy, rerun the workflow from the Actions tab. To roll back, revert the commit on `main`.
