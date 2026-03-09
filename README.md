## SMU Search Engine (Simplistic)

This project implements a simplified search engine for assignment purposes.
It downloads a small fixed set of pages from `smu.ca`, builds an inverted index,
ranks with TF-IDF, and serves results in a simple webpage.

### File to run

Run:

```bash
uv sync
uv run python jeevan_dhakal_download_pages.py
uv run python jeevan_dhakal_search_engine.py
```

Run the downloader first to populate `pages/` and `pages/url_map.json`, then open:

`http://127.0.0.1:8000`

### What it does

- Downloads a fixed set of SMU pages (via separate downloader script).
- Caches HTML in `pages/` to avoid re-downloading every run.
- Extracts visible text using BeautifulSoup.
- Tokenizes text, removes English stop words, and applies Porter stemming.
- Builds an inverted index and ranks results by TF-IDF.
- Shows top 3 ranked matches on a webpage with title, URL, and score.

### What it does not do

- No PageRank / link-based authority ranking.
- No phrase queries, boolean operators, or fuzzy search.
- No spell correction or autocomplete.
- No JavaScript rendering (static HTML only).
- No broad/real-time crawling beyond downloading a small fixed URL list.

### Ranking algorithm

TF-IDF:

- `TF(t, d) = count(t in d) / total_terms(d)`
- `IDF(t) = log((N + 1) / (df(t) + 1)) + 1` (smoothed IDF)
- `score(q, d) = sum(TF(t,d) * IDF(t))` over query terms

### Data searched

- Downloaded HTML from a fixed small list of `https://www.smu.ca` URLs.
- Local cached files in `pages/`.

### Assumptions

- Most useful content is available in static HTML.
- English stop-word list and stemming are acceptable normalization choices.
- User queries are keyword-based.

### Design artifact

- `design.png` contains a design sketch for the search engine pipeline.
