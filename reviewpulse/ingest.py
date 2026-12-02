"""Fetch App Store customer reviews from Apple's public RSS feed.

The feed returns up to 50 reviews per page and at most 10 pages
(about 500 most-recent reviews) per app per country.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict

import requests

RSS_URL = (
    "https://itunes.apple.com/{country}/rss/customerreviews/"
    "page={page}/id={app_id}/sortby=mostrecent/json"
)
MAX_PAGES = 10


@dataclass
class Review:
    review_id: str
    app_id: str
    country: str
    author: str
    version: str
    rating: int
    title: str
    content: str
    updated: str  # ISO timestamp, may be empty
    vote_sum: int
    vote_count: int

    def to_dict(self) -> dict:
        return asdict(self)


def _label(entry: dict, key: str, default: str = "") -> str:
    value = entry.get(key)
    if isinstance(value, dict):
        return str(value.get("label", default))
    return default


def parse_feed(payload: dict, app_id: str, country: str) -> list[Review]:
    """Turn one RSS JSON page into Review objects.

    Handles two quirks of the feed: a page with a single entry comes back
    as a dict rather than a list, and the first entry of some pages is
    app metadata with no rating, which is skipped.
    """
    entries = payload.get("feed", {}).get("entry", [])
    if isinstance(entries, dict):
        entries = [entries]

    reviews = []
    for e in entries:
        rating = _label(e, "im:rating")
        if not rating:
            continue  # app metadata entry, not a review
        author = e.get("author", {})
        reviews.append(
            Review(
                review_id=_label(e, "id"),
                app_id=str(app_id),
                country=country,
                author=_label(author, "name"),
                version=_label(e, "im:version") or "unknown",
                rating=int(rating),
                title=_label(e, "title"),
                content=_label(e, "content"),
                updated=_label(e, "updated"),
                vote_sum=int(_label(e, "im:voteSum", "0") or 0),
                vote_count=int(_label(e, "im:voteCount", "0") or 0),
            )
        )
    return reviews


def fetch_reviews(
    app_id: str,
    country: str = "us",
    pages: int = MAX_PAGES,
    session: requests.Session | None = None,
    pause: float = 0.3,
) -> list[Review]:
    """Fetch up to `pages` pages of the most recent reviews.

    Stops early when a page comes back empty. Network errors on a page
    after the first are tolerated so a partial result is still returned.
    """
    session = session or requests.Session()
    pages = max(1, min(pages, MAX_PAGES))
    out: list[Review] = []
    seen: set[str] = set()

    for page in range(1, pages + 1):
        url = RSS_URL.format(country=country, page=page, app_id=app_id)
        try:
            resp = session.get(url, timeout=15)
            resp.raise_for_status()
            batch = parse_feed(resp.json(), app_id, country)
        except (requests.RequestException, ValueError):
            if page == 1:
                raise
            break
        new = [r for r in batch if r.review_id not in seen]
        if not new:
            break
        seen.update(r.review_id for r in new)
        out.extend(new)
        time.sleep(pause)
    return out
