"""The ReviewPulse agent: an LLM that answers questions by calling tools.

Loop:
  1. Send the question plus tool schemas to the model.
  2. If the model asks for tools, run them (validated) and send results back.
  3. Repeat until the model answers in text or the step budget runs out.
  4. Check every review the answer cites was actually returned by a tool.

If no LLM is available, `release_brief` gives a deterministic report from
the same tools, so the app still works without an API key.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .tools import TOOLS, ReviewContext, call_tool

SYSTEM_PROMPT = """You are ReviewPulse, an analyst for App Store reviews of {app}.
Answer the user's question using ONLY facts returned by your tools.

Rules:
- Call tools to get data before answering. Do not guess numbers.
- When you mention specific reviews, cite them as [r:REVIEW_ID] using ids from tool results.
- Prefer concrete numbers: versions, ratings, % negative, change in points.
- If the tools do not contain the answer, say so plainly.
- Only call a rating change an improvement or a decline if find_regressions flags it;
  otherwise say the change is small or not statistically significant, especially for
  versions with few reviews.
- When a release did worse, call explain_release to say WHY (which complaints grew).
- Keep the answer short: a direct answer first, then 2-4 supporting bullets.
Known versions (oldest to newest): {versions}"""

CITATION = re.compile(r"\[r:([^\]\s]+)\]")


@dataclass
class AgentResult:
    answer: str
    trace: list[dict] = field(default_factory=list)
    cited_ids: list[str] = field(default_factory=list)
    unverified_ids: list[str] = field(default_factory=list)
    used_fallback: bool = False


def _collect_ids(obj, out: set[str]) -> None:
    """Gather every review id that appears anywhere in a tool result."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "review_id":
                out.add(str(v))
            elif k == "example_review_ids" and isinstance(v, list):
                out.update(str(x) for x in v)
            else:
                _collect_ids(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _collect_ids(v, out)


def check_citations(answer: str, retrieved: set[str]) -> tuple[str, list[str], list[str]]:
    """Mark citations that no tool returned, so made-up evidence is visible."""
    cited = CITATION.findall(answer)
    bad = sorted({c for c in cited if c not in retrieved})
    for c in bad:
        answer = answer.replace(f"[r:{c}]", "[unverified citation removed]")
    return answer, cited, bad


class ReviewAgent:
    def __init__(self, ctx: ReviewContext, client=None, max_steps: int = 6):
        self.ctx = ctx
        self.client = client
        self.max_steps = max_steps
        self.tool_schemas = [t.schema() for t in TOOLS.values()]

    def run(self, question: str, history: list[dict] | None = None) -> AgentResult:
        if self.client is None:
            return AgentResult(answer=release_brief(self.ctx), used_fallback=True)

        system = SYSTEM_PROMPT.format(app=self.ctx.app_name,
                                      versions=", ".join(self.ctx.versions[-12:]))
        messages = [{"role": "system", "content": system}, *(history or []),
                    {"role": "user", "content": question}]
        trace: list[dict] = []
        retrieved: set[str] = set()

        try:
            for _ in range(self.max_steps):
                msg = self.client.chat(messages, tools=self.tool_schemas)
                calls = msg.get("tool_calls") or []
                if not calls:
                    answer, cited, bad = check_citations(msg.get("content") or "", retrieved)
                    return AgentResult(answer, trace, cited, bad)

                messages.append({"role": "assistant", "content": msg.get("content") or "",
                                 "tool_calls": calls})
                for call in calls:
                    name = call["function"]["name"]
                    try:
                        args = json.loads(call["function"].get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = None  # validate_args turns this into an error message
                    result = call_tool(self.ctx, name, args)
                    _collect_ids(result, retrieved)
                    trace.append({"tool": name, "args": args, "result": result})
                    messages.append({"role": "tool", "tool_call_id": call["id"],
                                     "content": json.dumps(result, default=str,
                                                           separators=(",", ":"))[:6000]})

            # Step budget used up: ask for a final answer with no more tools.
            messages.append({"role": "user",
                             "content": "Answer now with the information you already have."})
            msg = self.client.chat(messages)
            answer, cited, bad = check_citations(msg.get("content") or "", retrieved)
            return AgentResult(answer, trace, cited, bad)

        except Exception as exc:  # LLM down, rate-limited, bad key...
            note = (f"_LLM unavailable ({type(exc).__name__}: {str(exc)[:200]}); "
                    f"showing the automatic brief._\n\n")
            return AgentResult(note + release_brief(self.ctx), trace, used_fallback=True)


def release_brief(ctx: ReviewContext) -> str:
    """Deterministic release-health report built from the same tools (no LLM)."""
    health = call_tool(ctx, "get_release_health", {"last_n": 6})
    regs = call_tool(ctx, "find_regressions", {})["regressions"]
    lines = [f"**Release health for {ctx.app_name}** ({health['total_reviews']} reviews)", ""]
    for v in health["versions"]:
        lines.append(f"- v{v['version']}: {v['avg_rating']}★ avg, "
                     f"{v['pct_negative']}% negative, {v['n']} reviews")
    lines.append("")
    if not regs:
        lines.append("No statistically significant rating regressions detected.")
    for r in regs:
        lines.append(f"**Regression in v{r['version']}:** rating {r['previous_avg_rating']} → "
                     f"{r['avg_rating']} ({r['change']:+}, 95% CI {r['ci_95']}).")
        diff = call_tool(ctx, "explain_release", {"version": r["version"]})
        for g in diff.get("growing_issues", []):
            lines.append(f"- '{g['topic']}' grew from {g['share_before_pct']}% to "
                         f"{g['share_now_pct']}% of reviews")
    issues = call_tool(ctx, "get_top_issues", {"top": 3})["issues"]
    if issues:
        lines += ["", "**Top complaint themes overall:**"]
        lines += [f"- {t['label']} ({t['n_reviews']} reviews, {t['avg_rating']}★ avg)"
                  for t in issues]
    return "\n".join(lines)
