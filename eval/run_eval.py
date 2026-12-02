"""Run the agent evaluation.

    export GROQ_API_KEY=gsk_...
    python -m eval.run_eval                  # all questions
    python -m eval.run_eval --limit 5        # quick check
    python -m eval.run_eval --model llama-3.1-8b-instant   # compare models

Writes eval/results/<model>_<timestamp>.json and eval/REPORT.md.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from reviewpulse.evaluation import run_eval, to_markdown
from reviewpulse.llm import ChatClient
from reviewpulse.tools import ReviewContext

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default=None, help="override LLM_MODEL")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--pause", type=float, default=4.0, help="seconds between questions")
    ap.add_argument("--retry-cooldown", type=float, default=30.0,
                    help="if a question hits the rate limit, wait this long and retry once")
    ap.add_argument("--max-steps", type=int, default=6)
    args = ap.parse_args()

    spec = json.loads((ROOT / "eval" / "questions.json").read_text())
    questions = spec["questions"][: args.limit] if args.limit else spec["questions"]
    df = pd.DataFrame(json.loads((ROOT / "data" / "sample_reviews.json").read_text())["reviews"])
    ctx = ReviewContext.build(df, app_name="Demo Music (synthetic)")
    client = ChatClient(model=args.model)

    def progress(i, n, row):
        mark = "✓" if row["answer_ok"] and row["tool_ok"] else "✗"
        note = " (LLM unavailable)" if row["fallback"] else (" (retried)" if row["retried"] else "")
        print(f"[{i:>2}/{n}] {mark} {row['id']} {row['tools_called']} {row['latency_s']}s{note}")

    rows, summary = run_eval(ctx, client, questions, max_steps=args.max_steps,
                             pause_s=args.pause, on_progress=progress,
                             retry_cooldown_s=args.retry_cooldown)

    out_dir = ROOT / "eval" / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    safe_model = client.model.replace("/", "_")
    (out_dir / f"{safe_model}_{stamp}.json").write_text(
        json.dumps({"model": client.model, "summary": summary, "rows": rows}, indent=1))
    report = to_markdown(summary, rows, client.model)
    (ROOT / "eval" / "REPORT.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
