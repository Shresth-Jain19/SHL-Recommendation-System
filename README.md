# SHL Assessment Recommender

Describe a role, paste a job description or link to a job posting, and get the SHL assessments that suit it best.

Built as a take-home assignment for a 2025 hackathon, with an intern role at SHL as the prize. This is version 2, rebuilt in December 2026. It is not an official SHL product.

![Search results for Java developers, limited to 40 minutes](docs/screenshot.png)

## Run it

With [Docker](https://docs.docker.com/get-docker/), nothing else needs to be installed:

```bash
docker build -t shl-recommender .
```

```bash
docker run --rm -p 8000:8000 shl-recommender
```

Open http://localhost:8000. The API documentation is at http://localhost:8000/docs.

The search model and index are inside the image, so the app needs no API key and searches work offline.

**Recommended for full job descriptions and links:** a free [Gemini API key](https://aistudio.google.com/apikey) lets the app shorten them before searching. Copy `.env.example` to `.env`, add the key, and add `--env-file .env` to the `docker run` command. Google may use free-tier content to improve its products, so do not send confidential job descriptions.

## How it works

1. **Read the input.** For a link, the app reads the job posting from the page. If the page needs a login, it asks you to paste the text.
2. **Search by meaning.** The text is compared with all 389 assessments using [BGE-base](https://huggingface.co/BAAI/bge-base-en-v1.5), compressed to 8-bit.
3. **Search by keyword.** BM25 finds exact names such as Excel or Selenium.
4. **Merge.** Reciprocal rank fusion favors assessments that rank high in both lists.
5. **Apply filters.** Limits such as "in 40 minutes" are read from short queries, or can be set by hand. Assessments with no listed length are kept.

| Part | Built with |
|---|---|
| Search | FastEmbed on ONNX Runtime, bm25s, NumPy |
| API | Python 3.14, FastAPI |
| Interface | React, TypeScript, Vite, Tailwind CSS |
| Reading job pages | HTTPX, Trafilatura |
| Tooling | uv, Ruff, pytest, Biome, Docker, GitHub Actions |

## Search quality

Scored on 25 hiring queries with 115 correct assessments, listed in `evaluation/queries.json`:

| Method | Recall@3 | Recall@5 | Recall@10 | Precision@3 | First correct result (MRR) |
|---|---|---|---|---|---|
| **This version** | **0.636** | **0.791** | **0.946** | **0.853** | **0.965** |
| 2025 version (MPNet) | 0.531 | 0.702 | 0.846 | 0.653 | 0.868 |
| Keyword search only | 0.535 | 0.686 | 0.861 | 0.720 | 0.904 |

A test fails if any of these five scores drops below the best that the 2025 methods reached. All scores are in [evaluation/results.md](evaluation/results.md).

**Read these with care:**
- **The set is small.** Against the 2025 version, the gains in precision@3 (+0.20, 95% interval +0.08 to +0.33) and recall@10 (+0.10, +0.01 to +0.21) are clear. The gains in recall@3 and recall@5 could still be chance.
- **The model was chosen on these same queries**, so expect slightly lower scores on new ones.
- **The labels were written by Claude** and have not been reviewed by the project owner yet.
- **Full job descriptions match less well.** All 25 queries are short. In a check of 14 real postings without the Gemini step, company background text often outweighed the skills. The app says so when this applies.

An earlier check of whether small open-source LLMs can judge relevance is in [evaluation/judge_results.md](evaluation/judge_results.md). It used the 2025 version's results.

## The data

`data/SHL_RAW.json` holds 389 assessments scraped from SHL's public catalog in 2025: all 377 individual tests found there and 12 pre-packaged job solutions.

SHL has since removed the catalog, so:
- Each result links to the closest page on SHL's current site, not to the assessment's own page.
- `scraper/scrape_catalog.py` currently stops and explains that the catalog is gone. It has been rebuilt and tested on hand-written sample pages only.
- Details may be out of date. The remote testing field says "yes" for all 389 assessments, which may be a scraping error, so the interface leaves it out. The API still returns it.

## API

```bash
curl http://localhost:8000/recommend -H "Content-Type: application/json" -d '{"query": "Java developers, done in 40 minutes", "top_k": 5}'
```

| Field | Default | Meaning |
|---|---|---|
| `query` | required | A role, a job description or a job posting URL |
| `top_k` | 5 | Number of results, 1 to 10 |
| `max_minutes` | none | Leave out longer assessments |
| `detect_time_limit` | true | Read a time limit from short queries |
| `individual_only` | false | Leave out pre-packaged job solutions |

`GET /health` reports whether the app is ready, which Gemini model it uses and, on Render, the running commit. Set `GEMINI_MODEL` to use a different Gemini model.

## Deploy

The app fits [Render](https://render.com)'s free plan: it peaked at 360 MB of the 512 MB limit in a local test with 20 searches at once. The button below uses the settings in `render.yaml`. Free apps sleep after 15 idle minutes and take about a minute to wake.

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Shresth-Jain19/SHL-Recommendation-System)

## Develop

You need [uv](https://docs.astral.sh/uv/) and Node.js 22.12 or later.

```bash
uv run uvicorn shl_recommender.api:app --reload
```

```bash
cd web && npm install && npm run dev
```

```bash
uv run pytest
```

```bash
uv run python evaluation/evaluate.py --methods app
```

```
src/shl_recommender/   catalog, search, job page reading, API
web/                   interface
scraper/               catalog scraper
evaluation/            labelled queries, scores and method comparison
data/                  scraped catalog and current SHL links
tests/                 tests, including the search quality check
```
