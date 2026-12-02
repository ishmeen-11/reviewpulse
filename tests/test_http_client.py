"""Exercise the real ChatClient over HTTP against a local fake OpenAI-compatible server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pandas as pd
import pytest

from reviewpulse.agent import ReviewAgent
from reviewpulse.llm import ChatClient, LLMError
from reviewpulse.tools import ReviewContext

ROOT = Path(__file__).resolve().parents[1]


class FakeOpenAI(BaseHTTPRequestHandler):
    requests_seen: list = []
    fail_first: int = 0

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOpenAI.requests_seen.append(body)
        if FakeOpenAI.fail_first > 0:
            FakeOpenAI.fail_first -= 1
            self.send_response(503)
            self.end_headers()
            return
        if self.headers.get("Authorization") != "Bearer test-key":
            self.send_response(401)
            self.end_headers()
            return
        tool_msgs = [m for m in body["messages"] if m["role"] == "tool"]
        if not tool_msgs:
            msg = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "explain_release", "arguments": '{"version": "9.3"}'}}]}
        else:
            result = json.loads(tool_msgs[-1]["content"])
            msg = {"role": "assistant",
                   "content": f"v9.3 fell to {result['avg_rating']} stars."}
        payload = json.dumps({"choices": [{"message": msg}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture(scope="module")
def server():
    srv = HTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


@pytest.fixture(scope="module")
def ctx():
    df = pd.DataFrame(json.loads((ROOT / "data" / "sample_reviews.json").read_text())["reviews"])
    return ReviewContext.build(df)


def test_agent_over_http(server, ctx):
    FakeOpenAI.requests_seen.clear()
    client = ChatClient(api_key="test-key", base_url=server, model="fake")
    res = ReviewAgent(ctx, client=client).run("Why did 9.3 do badly?")
    assert res.answer == "v9.3 fell to 2.58 stars." and res.trace[0]["tool"] == "explain_release"
    first, second = FakeOpenAI.requests_seen
    assert first["tools"] and first["tool_choice"] == "auto"
    # the follow-up must echo the assistant tool call and answer it with a tool message
    assert second["messages"][-2]["tool_calls"][0]["id"] == "call_1"
    assert second["messages"][-1] == {**second["messages"][-1], "role": "tool",
                                      "tool_call_id": "call_1"}


def test_client_retries_on_503(server, monkeypatch):
    monkeypatch.setattr("reviewpulse.llm.time.sleep", lambda s: None)
    FakeOpenAI.fail_first = 2
    client = ChatClient(api_key="test-key", base_url=server, model="fake")
    msg = client.chat([{"role": "user", "content": "hi"}], tools=None)
    assert msg["tool_calls"]  # third attempt succeeded


def test_client_does_not_retry_bad_key(server):
    FakeOpenAI.requests_seen.clear()
    with pytest.raises(LLMError, match="401"):
        ChatClient(api_key="wrong", base_url=server, model="fake").chat(
            [{"role": "user", "content": "hi"}])
    assert len(FakeOpenAI.requests_seen) == 1


def test_retry_delay_honors_provider_hints():
    from reviewpulse.llm import retry_delay

    class R:
        def __init__(self, headers=None, text=""):
            self.headers, self.text = headers or {}, text

    assert retry_delay(R({"retry-after": "3"}), 0) == 3.5
    assert retry_delay(R(text="Rate limit reached. Please try again in 7.25s."), 0) == 7.75
    assert retry_delay(R(text="Please try again in 1m2s"), 0) == 60.0  # capped at 60s
    assert retry_delay(None, 2) == 4.0


def test_eval_retries_rate_limited_question(ctx):
    from reviewpulse.evaluation import run_eval

    class FlakyThenFine:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, tools=None, temperature=0.1, json_mode=False):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("HTTP 429")
            return {"content": "v9.3 is the worst release."}

    q = [{"id": "x", "question": "worst release?", "expected_tools": [],
          "must_include": [["9.3"]]}]
    rows, summary = run_eval(ctx, FlakyThenFine(), q, retry_cooldown_s=0.01)
    assert rows[0]["retried"] and rows[0]["answer_ok"] and summary["fallback_pct"] == 0.0
