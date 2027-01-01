# [jpmdb](https://jpmdb.jeffbrennan.dev/)

A personalized movie and TV database for my friend Juan. He has kept a list of everything he watches, with a score out of 10, since 2016. This project matches that list to IMDb and turns it into a year-in-review site.

![Four screens from the 2026 site: the popcorn bucket, the timeline, scores by genre, and the top movie of the year](docs/site.png)

## How it works

1. Juan sends me a text file with every title he has watched, in order.
2. A Python pipeline reads the list, matches each title to IMDb, and exports the results as JSON.
3. A static SvelteKit site draws the charts from that JSON. There is no backend.

The list and the IMDb downloads live in `data/`, which is not in the repo. The exported JSON is, so you can run the site without running the pipeline.

## Run the site

Requires Node 22.

```bash
cd frontend
npm install
npm run dev
```

Then open http://localhost:5173.

## Update the data

Requires [uv](https://docs.astral.sh/uv/). Run everything from the project root.

Save the new list in `data/bronze/jp_movies/`, named like `2027-01-01_movie_list.txt`. The pipeline uses the file with the latest date. Each year starts with a heading that includes the year, followed by one title per line:

```text
Movies and TV: 2026
195. Nate Bargatze: Good for Nathan (8.4/10)
196. Gary Gulman: Grandiloquent (6.3/10)
197. Werwulf (4.9/10)
```

Then run each step in order:

```bash
# Download the latest IMDb titles and ratings
uv run python -m jpmdb.pipeline.silver.imdb

# Read the list
uv run python -m jpmdb.pipeline.silver.jpmdb

# Match each title to IMDb
uv run python -m jpmdb.pipeline.silver.jpmdb_with_imdb

# Build the final table
uv run python -m jpmdb.pipeline.gold.jpmdb

# Export the scores and stats for the site
uv run python -m jpmdb.pipeline.gold.analytics

# Export directors, creators, and cast
# (downloads about 1.1 GB from IMDb the first time)
uv run python -m jpmdb.pipeline.gold.credits
```

To query the tables with DuckDB, run `uv run python -m jpmdb.pipeline.create_db` and open `data/jpmdb.duckdb`.

### Fix a wrong match

Titles are matched by name and year, so a few end up on the wrong IMDb page. To fix one, add its ID and the correct IMDb ID to `jpmdb/pipeline/overrides.json`, then rerun from the matching step. IDs are the year and the position in that year's list:

```json
"2018_091": "tt5095030"
```

To go through unreviewed matches one at a time, run `uv run python -m jpmdb.pipeline.silver.review_matches review`.

## Update the site for a new year

The numbers and charts update with the data. These parts are written by hand:

- **Headlines:** `frontend/src/routes/+page.svelte`
- **Page title and description:** `frontend/src/app.html`
- **Top five posters:** `frontend/src/lib/components/TopFive.svelte`
- **Wedding section:** made for 2026. It uses `WeddingInvite.svelte`, `Countdown.svelte`, and `jpmdb/pipeline/wedding_picks.json`.

## Checks

```bash
uv run pytest
uv run ruff check
uv run ty check

cd frontend
npm run check
npm run build
```

## Deployment

Merging to `main` deploys the site to [jpmdb.jeffbrennan.dev](https://jpmdb.jeffbrennan.dev/). GitHub Actions runs the checks, builds a Docker image, and starts it on my VPS behind Traefik. Other branches are checked and built, but not deployed.

- **Redeploy:** rerun the Deploy workflow on `main` from the Actions tab.
- **Roll back:** revert the commit on `main`.
- **Required secrets:** `VPS_HOST`, `VPS_USER`, `VPS_SSH_KEY`, and `VPS_HOST_KEY`.

The workflow is in `.github/workflows/deploy.yml`, and the script it runs on the VPS is `scripts/deploy.sh`.

## Data source

Titles, ratings, and credits come from the [IMDb non-commercial datasets](https://developer.imdb.com/non-commercial-datasets/).
