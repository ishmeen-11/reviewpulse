import json
from pathlib import Path

import pandas as pd
import pytest

from reviewpulse import analytics as A
from reviewpulse.agent import ReviewAgent, check_citations, release_brief
from reviewpulse.ingest import fetch_reviews, parse_feed
from reviewpulse.store import ReviewStore
from reviewpulse.tools import TOOLS, ReviewContext, call_tool

DATA = Path(__file__).resolve().parents[1] / "data" / "sample_reviews.json"


@pytest.fixture(scope="module")
def df():
    return pd.DataFrame(json.loads(DATA.read_text())["reviews"])


@pytest.fixture(scope="module")
def ctx(df):
    return ReviewContext.build(df, app_name="Demo Music (synthetic)")


def rss_entry(i, rating=5, version="1.0", text="great"):
    return {"id": {"label": str(i)}, "author": {"name": {"label": f"u{i}"}},
            "im:version": {"label": version}, "im:rating": {"label": str(rating)},
            "title": {"label": "t"}, "content": {"label": text},
            "updated": {"label": "2026-11-01T00:00:00-07:00"},
            "im:voteSum": {"label": "0"}, "im:voteCount": {"label": "0"}}


# ---------------------------------------------------------------- ingest ---- #
def test_parse_feed_skips_app_metadata_entry():
    payload = {"feed": {"entry": [{"id": {"label": "app"}, "title": {"label": "App"}},
                                  rss_entry(1), rss_entry(2, rating=1)]}}
    reviews = parse_feed(payload, "123", "us")
    assert [r.review_id for r in reviews] == ["1", "2"]
    assert reviews[1].rating == 1


def test_parse_feed_single_entry_is_dict():
    reviews = parse_feed({"feed": {"entry": rss_entry(9)}}, "123", "us")
    assert len(reviews) == 1


class FakeResp:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class FakeSession:
    """Two pages of reviews, then an empty page."""

    def __init__(self):
        self.calls = 0

    def get(self, url, timeout):
        self.calls += 1
        if self.calls == 1:
            return FakeResp({"feed": {"entry": [rss_entry(i) for i in range(50)]}})
        if self.calls == 2:
            return FakeResp({"feed": {"entry": [rss_entry(i) for i in range(50, 60)]}})
        return FakeResp({"feed": {}})


def test_fetch_reviews_paginates_and_stops_on_empty_page():
    session = FakeSession()
    reviews = fetch_reviews("123", pages=10, session=session, pause=0)
    assert len(reviews) == 60 and session.calls == 3


def test_store_upsert_is_idempotent(tmp_path):
    store = ReviewStore(tmp_path / "t.db")
    rs = parse_feed({"feed": {"entry": [rss_entry(1), rss_entry(2)]}}, "123", "us")
    store.upsert(rs)
    store.upsert(rs)
    assert len(store.load("123")) == 2


# ------------------------------------------------------------- analytics ---- #
def test_version_ordering_is_numeric():
    assert A.order_versions(["1.10", "1.9", "1.2.1"]) == ["1.2.1", "1.9", "1.10"]


def test_detects_planted_regression_only(df):
    flags = A.detect_regressions(df)
    assert [f["version"] for f in flags] == ["9.3"]
    assert flags[0]["ci_95"][1] < 0


def test_no_regression_on_stable_ratings():
    rows = [{"review_id": f"{v}-{i}", "version": v, "rating": 4 + (i % 2),
             "title": "", "content": "ok"} for v in ["1.0", "1.1", "1.2"] for i in range(40)]
    assert A.detect_regressions(pd.DataFrame(rows)) == []


def test_release_diff_surfaces_new_issues(ctx):
    diff = A.release_diff(ctx.df, ctx.topics, ctx.assigned, "9.3")
    words = " ".join(g["topic"] for g in diff["growing_issues"])
    assert "crash" in words or "offline" in words or "disappeared" in words
    assert diff["avg_rating"] < diff["previous_avg_rating"]


def test_search_filters_by_version(ctx):
    hits = ctx.search_index.search("crashes on launch", version="9.3")
    assert hits and all(h["version"] == "9.3" for h in hits)


# ----------------------------------------------------------------- tools ---- #
def test_tool_validation_errors_are_returned_not_raised(ctx):
    assert "error" in call_tool(ctx, "explain_release", {})
    assert "error" in call_tool(ctx, "search_reviews", {"query": "x", "k": 99})
    assert "error" in call_tool(ctx, "nope", {})
    assert "error" in call_tool(ctx, "get_top_issues", {"version": "0.1"})


def test_version_sent_as_number_is_accepted(ctx):
    assert call_tool(ctx, "explain_release", {"version": 9.3})["version"] == "9.3"


def test_all_tools_have_valid_schemas():
    for t in TOOLS.values():
        s = t.schema()["function"]
        assert s["parameters"]["type"] == "object" and s["description"]


# ----------------------------------------------------------------- agent ---- #
class ScriptedClient:
    """Pretends to be the LLM: asks for a tool, then answers."""

    def __init__(self, final_answer):
        self.final_answer = final_answer
        self.turn = 0

    def chat(self, messages, tools=None, temperature=0.1):
        self.turn += 1
        if self.turn == 1:
            return {"content": "", "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "search_reviews",
                             "arguments": json.dumps({"query": "crashes on launch",
                                                      "version": "9.3", "k": 1})}}]}
        return {"content": self.final_answer}


def test_agent_runs_tools_and_flags_fake_citations(ctx):
    real_id = call_tool(ctx, "search_reviews", {"query": "crashes on launch", "version": "9.3",
                                                "k": 1})["results"][0]["review_id"]
    client = ScriptedClient(f"Crashes spiked in 9.3 [r:{real_id}] and [r:made-up-123].")
    res = ReviewAgent(ctx, client=client).run("Why did 9.3 do badly?")
    assert res.trace[0]["tool"] == "search_reviews"
    assert res.unverified_ids == ["made-up-123"]
    assert f"[r:{real_id}]" in res.answer and "made-up-123" not in res.answer


def test_agent_falls_back_when_llm_fails(ctx):
    class Broken:
        def chat(self, *a, **k):
            raise RuntimeError("rate limited")

    res = ReviewAgent(ctx, client=Broken()).run("anything")
    assert res.used_fallback and "Regression in v9.3" in res.answer


def test_agent_stops_at_step_budget(ctx):
    class Looping:
        def chat(self, messages, tools=None, temperature=0.1):
            if tools is None:
                return {"content": "final"}
            return {"content": "", "tool_calls": [{"id": "x", "type": "function",
                    "function": {"name": "get_release_health", "arguments": "{}"}}]}

    res = ReviewAgent(ctx, client=Looping(), max_steps=3).run("loop")
    assert res.answer == "final" and len(res.trace) == 3


def test_check_citations():
    text, cited, bad = check_citations("a [r:1] b [r:2]", {"1"})
    assert cited == ["1", "2"] and bad == ["2"] and "[r:2]" not in text


def test_brief_without_llm(ctx):
    assert "Regression in v9.3" in release_brief(ctx)
