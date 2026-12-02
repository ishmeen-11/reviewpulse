"""Have the LLM name each complaint theme from its example reviews.

NMF gives topics as word lists ("price, went family, subscription price").
A human-readable name ("Family plan price increase") is much easier to act
on. The LLM gets each topic's top terms and a few example reviews and must
return strict JSON. The output is validated, and any topic it fails to name
keeps its word-list label, so a bad response can't break the app.
"""

from __future__ import annotations

import json

import pandas as pd

PROMPT = """You name complaint themes found in App Store reviews.
For each topic below, write:
- "label": a specific name of at most 6 words (e.g. "Offline downloads deleted after update")
- "summary": one sentence describing what users are complaining about
Use only what the terms and examples show. Do not invent details.

Return JSON exactly like: {{"topics": [{{"topic_id": 0, "label": "...", "summary": "..."}}]}}

Topics:
{topics}"""


def _topic_block(topic: dict, df: pd.DataFrame, n_examples: int) -> str:
    rows = df.set_index("review_id")
    ids = [i for i in topic["example_review_ids"][:n_examples] if i in rows.index]
    examples = "\n".join(
        f'  - "{rows.at[i, "title"]}: {str(rows.at[i, "content"])[:200]}"' for i in ids
    )
    return f"topic_id {topic['topic_id']}\n  terms: {', '.join(topic['top_terms'])}\n{examples}"


def parse_labels(raw: str, topic_ids: set[int]) -> dict[int, dict]:
    """Validate the model's JSON. Returns {topic_id: {label, summary}} for good entries only."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}
    items = data.get("topics", []) if isinstance(data, dict) else []
    out = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            tid = int(item.get("topic_id"))
        except (TypeError, ValueError):
            continue
        label = str(item.get("label", "")).strip().strip('"')
        summary = str(item.get("summary", "")).strip()
        if tid in topic_ids and label and len(label.split()) <= 8 and len(label) <= 60:
            out[tid] = {"label": label, "summary": summary[:240]}
    return out


def label_topics(topics: list[dict], df: pd.DataFrame, client, n_examples: int = 4) -> list[dict]:
    """Return a copy of `topics` with LLM names. Falls back silently per topic."""
    if not topics or client is None:
        return topics
    blocks = "\n\n".join(_topic_block(t, df, n_examples) for t in topics)
    try:
        msg = client.chat([{"role": "user", "content": PROMPT.format(topics=blocks)}],
                          temperature=0.0, json_mode=True)
        names = parse_labels(msg.get("content") or "", {t["topic_id"] for t in topics})
    except Exception:
        names = {}
    labeled = []
    for t in topics:
        t = dict(t, term_label=t.get("term_label", t["label"]))
        if t["topic_id"] in names:
            t.update(names[t["topic_id"]], label_source="llm")
        else:
            t.setdefault("label_source", "terms")
        labeled.append(t)
    return labeled
