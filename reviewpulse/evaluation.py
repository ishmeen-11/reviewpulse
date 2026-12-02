"""Score the agent against questions with known answers.

Metrics (all from deterministic checks, no LLM-as-judge):
- tool_accuracy:      called at least one of the expected tools
- answer_accuracy:    every required fact group appears in the answer
- citation_precision: cited review ids that a tool actually returned / all cited ids
- citation_coverage:  questions that require evidence and got a verified citation
- abstention:         questions the data cannot answer, where the agent said so
- avg tool calls, p50/p95 latency, fallback rate
"""

from __future__ import annotations

import statistics
import time

from .agent import ReviewAgent


def _matches(answer: str, group: list[str]) -> bool:
    a = f" {answer.lower()} "
    return any(alt.lower() in a for alt in group)


def score_one(q: dict, result, latency_s: float) -> dict:
    called = [step["tool"] for step in result.trace]
    expected = q.get("expected_tools", [])
    # No expected tools means any (or no) tool use is acceptable.
    tool_ok = bool(set(called) & set(expected)) if expected else True
    facts_ok = all(_matches(result.answer, g) for g in q.get("must_include", []))
    verified = [c for c in result.cited_ids if c not in result.unverified_ids]
    row = {
        "id": q["id"],
        "category": q.get("category", ""),
        "tool_ok": bool(tool_ok),
        "answer_ok": bool(facts_ok and not result.used_fallback),
        "tools_called": called,
        "n_tool_calls": len(called),
        "cited": len(result.cited_ids),
        "unverified": len(result.unverified_ids),
        "latency_s": round(latency_s, 2),
        "fallback": result.used_fallback,
        "retried": False,
        "answer": result.answer,
    }
    if q.get("must_cite"):
        row["cite_ok"] = len(verified) > 0
    if q.get("should_abstain"):
        row["abstain_ok"] = bool(facts_ok)
    return row


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    cited = sum(r["cited"] for r in rows)
    unverified = sum(r["unverified"] for r in rows)
    lat = sorted(r["latency_s"] for r in rows)
    cite_rows = [r for r in rows if "cite_ok" in r]
    abstain_rows = [r for r in rows if "abstain_ok" in r]

    def pct(x, d):
        return round(100 * x / d, 1) if d else None

    return {
        "n_questions": n,
        "tool_accuracy_pct": pct(sum(r["tool_ok"] for r in rows), n),
        "answer_accuracy_pct": pct(sum(r["answer_ok"] for r in rows), n),
        "answered_accuracy_pct": pct(sum(r["answer_ok"] for r in rows if not r["fallback"]),
                                     sum(1 for r in rows if not r["fallback"])),
        "citation_precision_pct": pct(cited - unverified, cited),
        "citation_coverage_pct": pct(sum(r["cite_ok"] for r in cite_rows), len(cite_rows)),
        "abstention_pct": pct(sum(r["abstain_ok"] for r in abstain_rows), len(abstain_rows)),
        "avg_tool_calls": round(statistics.mean(r["n_tool_calls"] for r in rows), 2) if n else None,
        "p50_latency_s": lat[n // 2] if n else None,
        "p95_latency_s": lat[min(n - 1, int(n * 0.95))] if n else None,
        "fallback_pct": pct(sum(r["fallback"] for r in rows), n),
        "by_category": {
            c: pct(sum(r["answer_ok"] for r in rows if r["category"] == c),
                   sum(1 for r in rows if r["category"] == c))
            for c in sorted({r["category"] for r in rows})
        },
    }


def run_eval(ctx, client, questions: list[dict], max_steps: int = 6, pause_s: float = 0.0,
             on_progress=None, retry_cooldown_s: float = 0.0) -> tuple[list[dict], dict]:
    """Run every question. If the LLM was unavailable (e.g. rate limited) and
    retry_cooldown_s > 0, wait and retry that question once, so the score
    reflects the agent rather than the provider's quota. Retries are recorded."""
    agent = ReviewAgent(ctx, client=client, max_steps=max_steps)
    rows = []
    for i, q in enumerate(questions, 1):
        t0 = time.perf_counter()
        result = agent.run(q["question"])
        retried = False
        if result.used_fallback and retry_cooldown_s > 0:
            time.sleep(retry_cooldown_s)
            t0 = time.perf_counter()
            result = agent.run(q["question"])
            retried = True
        rows.append(score_one(q, result, time.perf_counter() - t0))
        rows[-1]["retried"] = retried
        if on_progress:
            on_progress(i, len(questions), rows[-1])
        if pause_s:
            time.sleep(pause_s)  # stay under free-tier rate limits
    return rows, summarize(rows)


def to_markdown(summary: dict, rows: list[dict], model: str) -> str:
    s = summary
    lines = [
        f"# ReviewPulse agent evaluation\n",
        f"Model: `{model}` · {s['n_questions']} questions on the synthetic demo dataset "
        f"(known ground truth).\n",
        "| Metric | Value |", "|---|---|",
        f"| Tool-selection accuracy | {s['tool_accuracy_pct']}% |",
        f"| Answer accuracy (all questions) | {s['answer_accuracy_pct']}% |",
        f"| Answer accuracy (questions the LLM answered) | {s['answered_accuracy_pct']}% |",
        f"| Citation precision (verified / cited) | {s['citation_precision_pct']}% |",
        f"| Evidence questions with a verified citation | {s['citation_coverage_pct']}% |",
        f"| Correct abstention on unanswerable questions | {s['abstention_pct']}% |",
        f"| Avg tool calls per question | {s['avg_tool_calls']} |",
        f"| Latency p50 / p95 | {s['p50_latency_s']}s / {s['p95_latency_s']}s |",
        f"| Fallback rate (LLM unavailable after retries) | {s['fallback_pct']}% |",
        f"| Questions retried after rate limiting | {sum(r.get('retried', False) for r in rows)} |",
        "", "**Answer accuracy by category:** " +
        ", ".join(f"{k} {v}%" for k, v in s["by_category"].items()), "",
        "## Failures", "",
    ]
    fails = [r for r in rows if not (r["answer_ok"] and r["tool_ok"])]
    if not fails:
        lines.append("None.")
    for r in fails:
        lines.append(f"- **{r['id']}** ({r['category']}) tools={r['tools_called']} "
                     f"tool_ok={r['tool_ok']} answer_ok={r['answer_ok']}: "
                     f"{r['answer'][:220].replace(chr(10), ' ')}")
    return "\n".join(lines) + "\n"
