import json
import re
from pathlib import Path

import pandas as pd
import pytest

from reviewpulse.evaluation import run_eval, summarize, to_markdown
from reviewpulse.tools import ReviewContext

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ctx():
    df = pd.DataFrame(json.loads((ROOT / "data" / "sample_reviews.json").read_text())["reviews"])
    return ReviewContext.build(df, app_name="Demo")


@pytest.fixture(scope="module")
def questions():
    return json.loads((ROOT / "eval" / "questions.json").read_text())["questions"]


class MockLLM:
    """Calls two tools, then answers by echoing tool output and citing a review.

    `honest=False` cites a review id that no tool returned, to check that the
    harness catches made-up evidence.
    """

    def __init__(self, honest=True):
        self.honest = honest

    def chat(self, messages, tools=None, temperature=0.1, json_mode=False):
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if not tool_msgs and tools:
            q = next(m["content"] for m in reversed(messages) if m["role"] == "user")
            return {"content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {
                    "name": "get_release_health", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {
                    "name": "search_reviews", "arguments": json.dumps({"query": q[:80]})}},
            ]}
        blob = " ".join(m["content"] for m in tool_msgs)
        ids = re.findall(r'"review_id":\s*"([^"]+)"', blob)
        if self.honest:
            cite = f"[r:{ids[0]}]" if ids else ""
        else:
            cite = "[r:invented-999]"
        return {"content": blob[:3000] + " " + cite}


def test_eval_runs_end_to_end(ctx, questions):
    rows, summary = run_eval(ctx, MockLLM(), questions)
    assert summary["n_questions"] == len(questions) == 24
    assert all(r["tools_called"] for r in rows)
    assert summary["citation_precision_pct"] == 100.0
    for key in ("tool_accuracy_pct", "answer_accuracy_pct", "citation_coverage_pct"):
        assert 0 <= summary[key] <= 100
    assert "# ReviewPulse agent evaluation" in to_markdown(summary, rows, "mock")


def test_eval_catches_invented_citations(ctx, questions):
    _, summary = run_eval(ctx, MockLLM(honest=False), questions[:5])
    assert summary["citation_precision_pct"] == 0.0
    assert summary["citation_coverage_pct"] in (0.0, None)


def test_question_file_is_well_formed(questions):
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids))
    for q in questions:
        assert q["question"] and isinstance(q["must_include"], list)
        assert all(isinstance(g, list) and g for g in q["must_include"])


def test_summary_handles_empty_categories():
    s = summarize([{"id": "x", "category": "c", "tool_ok": True, "answer_ok": False,
                    "tools_called": [], "n_tool_calls": 0, "cited": 0, "unverified": 0,
                    "latency_s": 1.0, "fallback": False, "answer": ""}])
    assert s["citation_precision_pct"] is None and s["answer_accuracy_pct"] == 0.0
