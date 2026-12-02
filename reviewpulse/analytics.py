"""Review analytics: release health, regression detection, issue topics, search.

Everything here is plain pandas / scikit-learn so it is fast, testable and
easy to explain. The agent calls these functions as tools.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# Words that appear in nearly every review and say nothing about the issue.
DOMAIN_STOPWORDS = {
    "app", "apple", "update", "just", "like", "really", "use", "using", "used",
    "would", "get", "got", "even", "one", "please", "fix", "time", "can", "cant",
    "don", "doesn", "didn", "im", "ive", "it's", "also", "still", "now", "new",
}


def _version_key(v: str) -> tuple:
    """Sort '1.10.2' after '1.9' (string sort gets this wrong)."""
    parts = re.findall(r"\d+", str(v))
    return tuple(int(p) for p in parts) if parts else (-1,)


def order_versions(versions) -> list[str]:
    return sorted({str(v) for v in versions}, key=_version_key)


# --------------------------------------------------------------------------- #
# Release health
# --------------------------------------------------------------------------- #
def version_summary(df: pd.DataFrame, min_reviews: int = 1) -> pd.DataFrame:
    """Per-version review count, mean rating and share of 1-2 star reviews."""
    if df.empty:
        return pd.DataFrame(columns=["version", "n", "avg_rating", "pct_negative"])
    g = df.groupby("version")
    out = pd.DataFrame(
        {
            "n": g.size(),
            "avg_rating": g["rating"].mean().round(2),
            "pct_negative": (g["rating"].apply(lambda s: (s <= 2).mean()) * 100).round(1),
        }
    ).reset_index()
    out = out[out["n"] >= min_reviews]
    order = order_versions(out["version"])
    out["version"] = pd.Categorical(out["version"], categories=order, ordered=True)
    return out.sort_values("version").reset_index(drop=True).astype({"version": str})


def _bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int):
    """95% bootstrap CI for mean(b) - mean(a)."""
    rng = np.random.default_rng(seed)
    diffs = (
        rng.choice(b, (n_boot, len(b))).mean(axis=1)
        - rng.choice(a, (n_boot, len(a))).mean(axis=1)
    )
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def detect_regressions(
    df: pd.DataFrame,
    min_reviews: int = 15,
    min_drop: float = 0.3,
    n_boot: int = 2000,
    seed: int = 7,
) -> list[dict]:
    """Flag releases whose rating dropped versus the previous release.

    A version is flagged only when (1) both it and the previous version
    have at least `min_reviews` reviews, (2) the mean rating fell by at
    least `min_drop` stars, and (3) the 95% bootstrap CI of the change
    lies entirely below zero, so small or noisy dips are not reported.
    """
    summ = version_summary(df, min_reviews=min_reviews)
    versions = list(summ["version"])
    flags = []
    for prev, cur in zip(versions, versions[1:]):
        a = df.loc[df["version"] == prev, "rating"].to_numpy(float)
        b = df.loc[df["version"] == cur, "rating"].to_numpy(float)
        delta = float(b.mean() - a.mean())
        lo, hi = _bootstrap_diff_ci(a, b, n_boot, seed)
        if delta <= -min_drop and hi < 0:
            flags.append(
                {
                    "version": cur,
                    "previous_version": prev,
                    "avg_rating": round(float(b.mean()), 2),
                    "previous_avg_rating": round(float(a.mean()), 2),
                    "change": round(delta, 2),
                    "ci_95": [round(lo, 2), round(hi, 2)],
                    "n": int(len(b)),
                    "previous_n": int(len(a)),
                }
            )
    return flags


# --------------------------------------------------------------------------- #
# Issue topics (TF-IDF + NMF)
# --------------------------------------------------------------------------- #
def _text(df: pd.DataFrame) -> pd.Series:
    return (df["title"].fillna("") + ". " + df["content"].fillna("")).str.strip()


def extract_topics(
    df: pd.DataFrame,
    n_topics: int = 6,
    max_rating: int | None = 2,
    n_terms: int = 5,
    seed: int = 0,
) -> tuple[list[dict], pd.DataFrame]:
    """Find recurring themes with TF-IDF + NMF.

    By default only 1-2 star reviews are used, so the topics are complaints.
    Returns (topics, assignments) where assignments maps review_id -> topic.
    """
    data = df if max_rating is None else df[df["rating"] <= max_rating]
    data = data.reset_index(drop=True)
    empty = pd.DataFrame(columns=["review_id", "topic_id", "weight"])
    if len(data) < 5:
        return [], empty

    stop = list(TfidfVectorizer(stop_words="english").get_stop_words() | DOMAIN_STOPWORDS)
    vec = TfidfVectorizer(stop_words=stop, ngram_range=(1, 2), min_df=2, max_df=0.6,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    try:
        X = vec.fit_transform(_text(data))
    except ValueError:  # vocabulary empty after filtering
        return [], empty
    k = max(1, min(n_topics, X.shape[0] - 1, X.shape[1] - 1))
    nmf = NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=400)
    W = nmf.fit_transform(X)
    terms = np.array(vec.get_feature_names_out())

    best = W.argmax(axis=1)
    weight = W.max(axis=1)
    assigned = pd.DataFrame(
        {"review_id": data["review_id"], "topic_id": best, "weight": weight.round(4)}
    )
    assigned = assigned[assigned["weight"] > 0]

    topics = []
    for t in range(k):
        members = assigned[assigned["topic_id"] == t]
        if members.empty:
            continue
        top_terms = terms[np.argsort(nmf.components_[t])[::-1][:n_terms]].tolist()
        rows = data.set_index("review_id").loc[members["review_id"]]
        examples = members.sort_values("weight", ascending=False)["review_id"].head(3).tolist()
        topics.append(
            {
                "topic_id": int(t),
                "label": ", ".join(top_terms[:3]),
                "top_terms": top_terms,
                "n_reviews": int(len(members)),
                "share_of_reviews": round(len(members) / len(data) * 100, 1),
                "avg_rating": round(float(rows["rating"].mean()), 2),
                "example_review_ids": examples,
            }
        )
    topics.sort(key=lambda d: d["n_reviews"], reverse=True)
    return topics, assigned


def topic_share_by_version(df: pd.DataFrame, assigned: pd.DataFrame) -> pd.DataFrame:
    """Percent of each version's reviews that fall in each topic."""
    if assigned.empty:
        return pd.DataFrame()
    m = df[["review_id", "version"]].merge(assigned, on="review_id")
    totals = df.groupby("version").size()
    counts = m.groupby(["version", "topic_id"]).size().unstack(fill_value=0)
    share = (counts.div(totals.reindex(counts.index), axis=0) * 100).round(1)
    return share.reindex(order_versions(share.index))


def release_diff(df: pd.DataFrame, topics: list[dict], assigned: pd.DataFrame,
                 version: str, top: int = 3) -> dict:
    """What changed in `version` versus the release before it.

    Compares rating, negative share and per-topic share, and returns the
    topics that grew the most, i.e. the likely cause of a bad release.
    """
    versions = order_versions(df["version"])
    if version not in versions:
        return {"error": f"version {version!r} not found", "known_versions": versions}
    i = versions.index(version)
    if i == 0:
        return {"error": f"{version} is the oldest version in the data; nothing to compare"}
    prev = versions[i - 1]
    summ = version_summary(df).set_index("version")
    share = topic_share_by_version(df, assigned)
    labels = {t["topic_id"]: t["label"] for t in topics}
    growing = []
    if not share.empty and version in share.index and prev in share.index:
        delta = (share.loc[version] - share.loc[prev]).sort_values(ascending=False)
        for tid, d in delta.head(top).items():
            if d <= 0:
                continue
            growing.append({
                "topic": labels.get(int(tid), str(tid)),
                "share_now_pct": float(share.at[version, tid]),
                "share_before_pct": float(share.at[prev, tid]),
                "change_pts": round(float(d), 1),
            })
    return {
        "version": version,
        "previous_version": prev,
        "avg_rating": float(summ.at[version, "avg_rating"]),
        "previous_avg_rating": float(summ.at[prev, "avg_rating"]),
        "pct_negative": float(summ.at[version, "pct_negative"]),
        "previous_pct_negative": float(summ.at[prev, "pct_negative"]),
        "growing_issues": growing,
    }


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #
class ReviewSearch:
    """TF-IDF keyword search over review text."""

    mode = "keyword (TF-IDF)"

    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.X = self.vec.fit_transform(_text(self.df)) if len(self.df) else None

    def search(self, query: str, k: int = 5, version: str | None = None,
               max_rating: int | None = None) -> list[dict]:
        if self.X is None or not query.strip():
            return []
        scores = linear_kernel(self.vec.transform([query]), self.X).ravel()
        mask = np.ones(len(self.df), dtype=bool)
        if version:
            mask &= (self.df["version"] == version).to_numpy()
        if max_rating:
            mask &= (self.df["rating"] <= max_rating).to_numpy()
        scores = np.where(mask, scores, -1)
        results, seen_text = [], set()
        for i in np.argsort(scores)[::-1]:
            if scores[i] <= 0 or len(results) >= k:
                break
            text = str(self.df.at[i, "content"]).strip().lower()
            if text in seen_text:  # skip near-identical copies
                continue
            seen_text.add(text)
            results.append(review_card(self.df.iloc[i], score=float(scores[i])))
        return results


def review_card(row, score: float | None = None, max_chars: int = 280) -> dict:
    card = {
        "review_id": str(row["review_id"]),
        "version": str(row["version"]),
        "rating": int(row["rating"]),
        "title": str(row["title"]),
        "content": str(row["content"])[:max_chars],
    }
    if score is not None:
        card["relevance"] = round(score, 3)
    return card
