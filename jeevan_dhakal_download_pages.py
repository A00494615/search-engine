"""
Download a fixed set of SMU pages before running the search engine.

Usage:
    python jeevan_dhakal_download_pages.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List
from urllib.parse import urlparse

import requests


ALLOWED_DOMAIN = "smu.ca"
REQUEST_TIMEOUT = 10
REQUEST_DELAY_SECONDS = 0.2
PAGES_DIR = Path("pages")
URL_MAP_PATH = PAGES_DIR / "url_map.json"
SEED_URLS = [
    "https://www.smu.ca",
    "https://www.smu.ca/academics/",
    "https://www.smu.ca/admission/",
    "https://www.smu.ca/student-life/",
    "https://www.smu.ca/research/",
    "https://www.smu.ca/international/",
]


def safe_doc_id(index: int) -> str:
    return f"doc_{index:05d}"


def is_internal_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and parsed.netloc.endswith(ALLOWED_DOMAIN)


def download_smu_pages(
    seed_urls: List[str] | None = None,
    delay_seconds: float = REQUEST_DELAY_SECONDS,
) -> Dict[str, str]:
    """
    Download a fixed set of SMU pages and write them to pages/doc_*.html.
    Returns a mapping of doc_id -> URL.
    """
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    urls = seed_urls or SEED_URLS
    url_map: Dict[str, str] = {}

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "SMU-Assignment-SearchEngine/1.0 "
                "(educational project; fixed seed download)"
            )
        }
    )

    for current_url in urls:
        if not is_internal_url(current_url):
            continue

        html = None
        try:
            response = session.get(current_url, timeout=REQUEST_TIMEOUT)
            if response.status_code != 200 or "text/html" not in response.headers.get(
                "Content-Type", ""
            ):
                print(f"Skipped {current_url} (status/content-type)")
                continue
            html = response.text
        except requests.RequestException:
            # Local TLS trust can fail on some machines; retrying insecurely for assignment.
            try:
                response = session.get(current_url, timeout=REQUEST_TIMEOUT, verify=False)
                if response.status_code != 200 or "text/html" not in response.headers.get(
                    "Content-Type", ""
                ):
                    print(f"Skipped {current_url} (status/content-type)")
                    continue
                html = response.text
            except requests.RequestException as exc:
                print(f"Failed {current_url}: {exc}")
                continue

        if not html:
            continue

        doc_id = safe_doc_id(len(url_map) + 1)
        html_path = PAGES_DIR / f"{doc_id}.html"
        html_path.write_text(html, encoding="utf-8", errors="ignore")
        url_map[doc_id] = current_url
        print(f"Downloaded {doc_id} -> {current_url}")
        time.sleep(delay_seconds)

    URL_MAP_PATH.write_text(json.dumps(url_map, indent=2), encoding="utf-8")
    print(f"\nSaved {len(url_map)} page(s) to {PAGES_DIR}/ and URL map to {URL_MAP_PATH}.")
    return url_map


def main() -> None:
    print("Downloading fixed SMU pages...")
    url_map = download_smu_pages()
    if not url_map:
        print("No pages downloaded. Check network/TLS and try again.")


if __name__ == "__main__":
    main()
