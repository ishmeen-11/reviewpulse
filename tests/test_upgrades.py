import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reviewpulse.analytics import ReviewSearch, extract_topics
from reviewpulse.llm_labels import label_topics, parse_labels
from reviewpulse.semantic import HybridSearch, rrf
from reviewpulse.tools import ReviewContext, call_tool

DATA = Path(__file__).resolve().parents[1] / "data" / "sample_reviews.json"

# A tiny stand-in for a sentence-embedding model: texts that mention the same
# concept get similar vectors, even with different words (synonyms).
CONCEPTS = {
    "crash": ["crash", "force close", "closes", "won't open", "cannot open"],
    "offline": ["offline", "download", "disappeared", "vanish"],
    "price": ["price", "expensive", "subscription", "cost"],
    "search": ["search", "find"],
}


def fake_encoder(texts):
    vecs = []
    for t in texts:
        t = t.lower()
        v = [sum(w in t for w in words) for words in CONCEPTS.values()]
        v = np.array(v + [0 if any(v) else 1], float)  # last dim = "none of these"
        vecs.append(v / np.linalg.norm(v))
    return np.vstack(vecs)


@pytest.fixture(scope="module")
def df():
    return pd.DataFrame(json.loads(DATA.read_text())["reviews"])


# --------------------------------------------------------------- hybrid ---- #
def test_rrf_rewards_documents_ranked_well_in_both_lists():
    fused = [doc for doc, _ in rrf([[1, 2, 3], [3, 1, 4]])]
    assert fused[0] == 1 and set(fused) == {1, 2, 3, 4}


def test_hybrid_finds_synonyms_keyword_search_misses(df):
    query = "force closes"
    assert ReviewSearch(df).search(query) == []          # no shared words
    hits = HybridSearch(df, fake_encoder).search(query, k=2)  # 2 distinct crash texts exist
    assert hits and all("crash" in (h["title"] + h["content"]).lower() for h in hits)


def test_hybrid_respects_filters(df):
    hits = HybridSearch(df, fake_encoder).search("downloads gone", version="9.4", k=5)
    assert hits and all(h["version"] == "9.4" for h in hits)


def test_context_uses_hybrid_when_encoder_given(df):
    ctx = ReviewContext.build(df, encoder=fake_encoder)
    assert "hybrid" in ctx.search_index.mode
    assert call_tool(ctx, "search_reviews", {"query": "force closes"})["results"]


# --------------------------------------------------------- topic naming ---- #
class LabelClient:
    def __init__(self, content):
        self.content = content

    def chat(self, messages, tools=None, temperature=0.1, json_mode=False):
        assert json_mode
        return {"content": self.content}


def test_parse_labels_validates_output():
    raw = json.dumps({"topics": [
        {"topic_id": 0, "label": "Crashes on launch", "summary": "App won't open."},
        {"topic_id": 99, "label": "Not a real topic"},
        {"topic_id": 1, "label": "This label is far too long to be a useful short name"},
        {"topic_id": "2", "label": "Price increase"},
    ]})
    out = parse_labels(raw, {0, 1, 2})
    assert set(out) == {0, 2} and out[0]["label"] == "Crashes on launch"
    assert parse_labels("not json", {0}) == {}


def test_label_topics_falls_back_per_topic(df):
    topics, _ = extract_topics(df)
    first = topics[0]["topic_id"]
    raw = json.dumps({"topics": [{"topic_id": first, "label": "Named by LLM", "summary": "s"}]})
    labeled = label_topics(topics, df, LabelClient(raw))
    assert labeled[0]["label"] == "Named by LLM" and labeled[0]["label_source"] == "llm"
    assert all(t["label_source"] == "terms" for t in labeled[1:])
    assert labeled[1]["label"] == topics[1]["label"]  # unchanged


def test_label_topics_survives_broken_llm(df):
    class Broken:
        def chat(self, *a, **k):
            raise RuntimeError("down")
    topics, _ = extract_topics(df)
    assert [t["label"] for t in label_topics(topics, df, Broken())] == [t["label"] for t in topics]
