"""
SMU Search Engine (Assignment Implementation)

What this does
- Loads pre-downloaded pages from the SMU website (https://www.smu.ca).
- Builds a searchable index from local cached HTML files in `pages/`.
- Parses visible text from HTML, tokenizes, removes stop words, and stems tokens.
- Builds an inverted index and ranks results using a TF-IDF scoring model.
- Provides a simple webpage interface for interactive search.

What this does NOT do
- No web-scale crawling or real-time internet indexing.
- No PageRank or link-analysis ranking signals.
- No phrase search, boolean operators (AND/OR/NOT), or fuzzy matching.
- No spell correction, autocomplete, or query expansion.
- No JavaScript rendering; only static HTML responses are parsed.
- No duplicate/near-duplicate detection.

Ranking algorithm
- TF-IDF:
  - TF(t, d) = count(t in d) / total_terms(d)
  - IDF(t) = log((N + 1) / (df(t) + 1)) + 1
  - score(q, d) = sum(TF(t, d) * IDF(t)) for all query terms t
- Query and document terms are normalized using lowercasing, stop-word removal,
  and Porter stemming.

Data searched
- Pre-downloaded pages from smu.ca stored in local cache.
- URL metadata stored in `pages/url_map.json`.

Assumptions
- Most useful content is available in static HTML.
- English-language tokenization and stop words are sufficient.
- Query intent is keyword based rather than full natural-language QA.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import nltk
from bs4 import BeautifulSoup
from flask import Flask, request
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


ALLOWED_DOMAIN = "smu.ca"
TOP_K_RESULTS = 3

PAGES_DIR = Path("pages")
URL_MAP_PATH = PAGES_DIR / "url_map.json"

TOKEN_RE = re.compile(r"[a-zA-Z]+")
STEMMER = PorterStemmer()

HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>SMU Search Engine</title>
    <style>
      body { font-family: Arial, sans-serif; margin: 2rem auto; max-width: 900px; line-height: 1.5; }
      input[type="text"] { width: 70%; padding: 0.5rem; }
      button { padding: 0.55rem 0.8rem; }
      .meta { color: #555; margin-top: 0.5rem; }
      .error { color: #b00020; font-weight: bold; }
      .result { margin: 1rem 0; padding-bottom: 0.7rem; border-bottom: 1px solid #ddd; }
    </style>
  </head>
  <body>
    <h1>SMU Search Engine</h1>
    <p class="meta">Searches pre-downloaded SMU pages using TF-IDF.</p>
    <form method="get" action="/">
      <input type="text" name="q" placeholder="Type your search query..." value="{{query}}" />
      <button type="submit">Search</button>
    </form>
    {% if error %}
      <p class="error">{{error}}</p>
    {% endif %}
    {% if query and not error %}
      <p class="meta">Showing top {{results|length}} result(s) for "<strong>{{query}}</strong>"</p>
      {% if results %}
        {% for r in results %}
          <div class="result">
            <div><strong>{{loop.index}}. {{r.title}}</strong></div>
            <div><a href="{{r.url}}" target="_blank" rel="noreferrer">{{r.url}}</a></div>
            <div>Score: {{r.score}}</div>
          </div>
        {% endfor %}
      {% else %}
        <p>No matching results found.</p>
      {% endif %}
    {% endif %}
  </body>
</html>
"""


@dataclass
class Document:
    doc_id: str
    url: str
    title: str
    tokens: List[str]

    @property
    def length(self) -> int:
        return len(self.tokens)


def ensure_nltk_data() -> None:
    """Download required NLTK resources if they are not already available."""
    try:
        stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)


def load_cached_url_map() -> Dict[str, str]:
    """
    Load cached URL metadata written by the downloader script.
    """
    if not URL_MAP_PATH.exists():
        raise FileNotFoundError(
            "Missing pages/url_map.json. Run jeevan_dhakal_download_pages.py first."
        )

    try:
        url_map = json.loads(URL_MAP_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid pages/url_map.json. Re-run downloader script.") from exc

    if not isinstance(url_map, dict) or not url_map:
        raise ValueError("No downloaded pages found. Re-run downloader script.")

    return url_map


def extract_visible_text(html: str) -> Tuple[str, str]:
    """Extract title and visible body text from HTML."""
    soup = BeautifulSoup(html, "html.parser")

    for removable in soup(["script", "style", "noscript"]):
        removable.decompose()

    title = soup.title.get_text(strip=True) if soup.title else "Untitled"
    text = soup.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text)
    return title, text


def tokenize(text: str, stop_words: Set[str]) -> List[str]:
    """
    Lowercase, keep alphabetic tokens, remove stop words, and stem.
    """
    raw_tokens = TOKEN_RE.findall(text.lower())
    filtered = [tok for tok in raw_tokens if tok not in stop_words and len(tok) > 1]
    return [STEMMER.stem(tok) for tok in filtered]


def load_documents(url_map: Dict[str, str], stop_words: Set[str]) -> List[Document]:
    """Parse cached HTML files into tokenized documents."""
    documents: List[Document] = []
    for doc_id, url in url_map.items():
        html_path = PAGES_DIR / f"{doc_id}.html"
        if not html_path.exists():
            continue
        html = html_path.read_text(encoding="utf-8", errors="ignore")
        title, text = extract_visible_text(html)
        tokens = tokenize(text, stop_words)
        if not tokens:
            continue
        documents.append(Document(doc_id=doc_id, url=url, title=title, tokens=tokens))
    return documents


def build_index(
    documents: Iterable[Document],
) -> Tuple[Dict[str, Dict[str, int]], Dict[str, float], Dict[str, Dict[str, str | int]]]:
    """
    Build inverted index and IDF values.
    Returns:
    - inverted_index: term -> {doc_id: raw_term_count}
    - idf: term -> inverse document frequency
    - doc_meta: doc_id -> metadata fields
    """
    docs = list(documents)
    n_docs = len(docs)
    inverted_index: Dict[str, Dict[str, int]] = defaultdict(dict)
    doc_meta: Dict[str, Dict[str, str | int]] = {}

    for doc in docs:
        term_counts = Counter(doc.tokens)
        for term, count in term_counts.items():
            inverted_index[term][doc.doc_id] = count
        doc_meta[doc.doc_id] = {
            "url": doc.url,
            "title": doc.title,
            "length": doc.length,
        }

    idf: Dict[str, float] = {}
    for term, postings in inverted_index.items():
        df = len(postings)
        if df > 0 and n_docs > 0:
            # Smoothed IDF prevents common terms from getting exact zero weight.
            idf[term] = math.log((n_docs + 1) / (df + 1)) + 1.0
        else:
            idf[term] = 0.0

    return dict(inverted_index), idf, doc_meta


def score_query(
    query: str,
    inverted_index: Dict[str, Dict[str, int]],
    idf: Dict[str, float],
    doc_meta: Dict[str, Dict[str, str | int]],
    stop_words: Set[str],
) -> List[Tuple[str, float]]:
    """Compute TF-IDF scores for all documents matching the query."""
    query_terms = tokenize(query, stop_words)
    if not query_terms:
        return []

    scores: Dict[str, float] = defaultdict(float)
    for term in query_terms:
        postings = inverted_index.get(term, {})
        term_idf = idf.get(term, 0.0)
        for doc_id, raw_tf in postings.items():
            doc_len = int(doc_meta[doc_id]["length"])
            if doc_len <= 0:
                continue
            tf = raw_tf / doc_len
            scores[doc_id] += tf * term_idf

    ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    return ranked


def build_search_engine():
    """Load cached pages, parse documents, and build index structures."""
    ensure_nltk_data()
    stop_words = set(stopwords.words("english"))

    url_map = load_cached_url_map()
    documents = load_documents(url_map, stop_words)
    if not documents:
        raise ValueError(
            "No indexable documents found in pages/. Run jeevan_dhakal_download_pages.py again."
        )
    inverted_index, idf, doc_meta = build_index(documents)

    print(f"Indexed {len(doc_meta)} document(s) from {ALLOWED_DOMAIN}.")
    return inverted_index, idf, doc_meta, stop_words


def create_app() -> Flask:
    app = Flask(__name__)

    try:
        print("Building SMU search index from cached pages...")
        inverted_index, idf, doc_meta, stop_words = build_search_engine()
        load_error = None
    except Exception as exc:  # pylint: disable=broad-except
        inverted_index, idf, doc_meta, stop_words = {}, {}, {}, set()
        load_error = str(exc)

    @app.get("/")
    def home():
        query = request.args.get("q", "").strip()
        results_payload: List[Dict[str, str]] = []

        if query and not load_error:
            ranked_results = score_query(query, inverted_index, idf, doc_meta, stop_words)
            for doc_id, score in ranked_results[:TOP_K_RESULTS]:
                results_payload.append(
                    {
                        "title": str(doc_meta[doc_id]["title"]),
                        "url": str(doc_meta[doc_id]["url"]),
                        "score": f"{score:.6f}",
                    }
                )

        return app.jinja_env.from_string(HTML_TEMPLATE).render(
            query=query, results=results_payload, error=load_error
        )

    return app


def main() -> None:
    app = create_app()
    app.run(host="127.0.0.1", port=8000, debug=False)


if __name__ == "__main__":
    main()
