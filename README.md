# ReviewPulse

![tests](https://github.com/ishmeen-11/reviewpulse/actions/workflows/tests.yml/badge.svg)

**An App Store review intelligence agent.** Point it at any iOS app and it pulls the most recent
App Store reviews, finds which release made ratings drop, explains *why* (which complaints grew),
and lets you ask questions in plain English to a tool-calling LLM agent whose answers are grounded
in real reviews.

![Release health](docs/release_health.png)

## What it does

| Feature | How |
|---|---|
| **Ingest** reviews for any app and country | Apple's public RSS feed (up to 500 most recent reviews), stored in SQLite so data builds up across runs |
| **Release health**: rating and % negative per version | pandas, numeric version sorting (1.10 > 1.9) |
| **Regression detection**: which release got worse | Rating drop ≥ 0.3★ vs the previous release **and** a 95% bootstrap CI entirely below zero, so noisy dips are ignored |
| **Complaint themes** | TF-IDF + NMF topic model on 1-2★ reviews, plus each theme's share per version; the LLM names each theme from its example reviews (validated JSON, falls back to term labels) |
| **Hybrid search** | Sentence embeddings (MiniLM) + TF-IDF fused with Reciprocal Rank Fusion, so "force closes" finds "crashes on launch" |
| **Root cause of a bad release** | `release_diff`: which themes grew most versus the previous version |
| **Ask ReviewPulse** | LLM agent (Groq, GPT-OSS 120B by default) that calls 5 tools and cites reviews as `[r:ID]` |
| **Grounding check** | Every citation is checked against the review ids the tools actually returned; anything else is removed and flagged |
| **Works without an LLM** | Deterministic release brief from the same tools if there is no key or the API fails |
| **Evaluation harness** | 24 questions with known answers, scored on tool selection, answer accuracy, citation precision and abstention |

![Top issues](docs/top_issues.png)

## Architecture

```mermaid
flowchart LR
    RSS[App Store RSS feed] --> I[ingest.py<br/>fetch + parse]
    I --> DB[(SQLite<br/>store.py)]
    DB --> A[analytics.py<br/>health · regressions · NMF topics · search]
    A --> T[tools.py<br/>5 tools + JSON schemas + validation]
    T --> AG[agent.py<br/>tool-calling loop + citation check]
    LLM[Groq / any OpenAI-compatible API<br/>llm.py] <--> AG
    AG --> UI[app.py<br/>Streamlit]
    A --> UI
```

### The agent loop (`reviewpulse/agent.py`)

1. Send the question, a system prompt and the 5 tool schemas to the LLM.
2. If the model requests tools, `call_tool` validates the arguments against the schema and runs
   them. Bad arguments come back as `{"error": ...}` so the model can correct itself; the app never crashes.
3. Tool results go back to the model. This repeats until it answers, up to a **step budget** (6).
   If it runs out, the model is asked to answer with what it has.
4. **Citation check**: any `[r:ID]` the tools did not return is removed and reported.
5. If the LLM fails (no key, rate limit, outage), the user gets the deterministic brief.

### Tools the agent can call

| Tool | Returns |
|---|---|
| `get_release_health(last_n)` | rating, n and % negative per version |
| `find_regressions(min_reviews)` | releases with a significant rating drop |
| `get_top_issues(version, top)` | complaint themes, overall or for one version, with example review ids |
| `explain_release(version)` | change vs the previous release and the fastest-growing themes |
| `search_reviews(query, version, max_rating, k)` | matching reviews with ids and text |

## Run it

```bash
git clone https://github.com/ishmeen-11/reviewpulse && cd reviewpulse
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q                 # 33 tests, no API key or network needed
streamlit run app.py
```

- **Live mode:** pick an Apple app (Music, TV, Podcasts, Books, Store) or paste any App Store id
  (the number after `id` in an apps.apple.com URL).
- **Demo mode:** synthetic data (`data/sample_reviews.json`) with a planted bad release in v9.3, made by
  `scripts/make_sample_data.py`. It's used for tests and offline demos. **It is not real review data.**
- **Chat:** paste a free Groq key (console.groq.com) in the sidebar, or put it in `.streamlit/secrets.toml`.
  To use Gemini or OpenAI instead, set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` (see `llm.py`).

### Deploy (free)
Push to GitHub → share.streamlit.io → New app → pick the repo and `app.py` → add `GROQ_API_KEY`
under *Secrets*.

## Evaluation

`eval/questions.json` holds 24 questions about the demo dataset, where the right answers are known
because the data is generated. They cover metrics, regressions, root cause, complaint themes, evidence
requests and two questions the data **cannot** answer (battery drain, daily active users). Every check is
deterministic; there's no LLM-as-judge.

```bash
export GROQ_API_KEY=gsk_...
python -m eval.run_eval            # writes eval/REPORT.md and eval/results/*.json
python -m eval.run_eval --model llama-3.1-8b-instant   # compare a smaller model
```

| Metric | What it measures |
|---|---|
| Tool-selection accuracy | called at least one appropriate tool |
| Answer accuracy | every required fact (e.g. "9.3", "2.58", "crash") appears in the answer |
| Citation precision | cited review ids that a tool actually returned / all cited ids |
| Citation coverage | evidence questions answered with at least one verified citation |
| Abstention | says "the data doesn't show this" instead of inventing an answer |
| Latency p50/p95, tool calls, fallback rate | cost and reliability |

If a question hits the provider's rate limit, the runner waits and retries it once; the report
shows accuracy on all questions and on the questions the LLM actually answered, plus the fallback
rate, so quota problems aren't confused with agent mistakes. The latest report shows in the app's
**Evaluation** tab.

## Testing

33 pytest tests run in CI on every push (GitHub Actions, Python 3.9, 3.11 and 3.12), with no network or API key:
- ingest parsing and pagination with a fake HTTP session; SQLite upsert idempotency
- regression detection catches the planted bad release and ignores stable ones
- tool argument validation (bad types, out-of-range values, unknown tools)
- agent loop with a scripted fake LLM: tool use, step budget, fallback, invented citations removed
- the real HTTP client against a local fake OpenAI-compatible server: tool-call message format,
  retries on 503, no retry on 401, honoring the provider's "retry after" time on 429
- hybrid search finds synonyms that keyword search misses (with a toy encoder)
- LLM topic naming: JSON validation and per-topic fallback
- the evaluation harness end to end, including catching a model that invents citations

## Design decisions (interview talking points)

- **Bootstrap CI for regressions, not just "the rating went down".** App Store ratings are noisy and
  small releases have few reviews. Requiring a minimum n and a CI below zero cuts false alarms.
- **Classic ML for analytics, LLM only for reasoning and language.** NMF topics and TF-IDF search are fast,
  cheap, deterministic and testable. The LLM decides *which* analyses to run and explains the results.
- **Tools return structured JSON with ids.** That makes answers checkable: the citation check can
  verify evidence instead of trusting the model.
- **Fail soft.** Tool errors become messages to the model, the loop has a step budget, the LLM client
  retries 429/5xx with exponential backoff, and there's a no-LLM fallback.
- **Provider-agnostic client.** Any OpenAI-compatible endpoint works, so the model can be swapped without code changes.
- **RRF instead of weighted score blending.** TF-IDF and cosine scores live on different scales; fusing
  ranks avoids tuning a weight and is robust when one retriever returns nothing.
- **Evaluate with checks, not vibes.** Synthetic data with a planted regression gives ground truth, so
  the agent's accuracy and grounding can be measured and compared across models and prompts.

## Limitations and next steps

- The RSS feed only returns ~500 recent reviews per app per country. Running ingestion on a schedule
  (the SQLite store dedupes) builds history over time.
- The evaluation set is synthetic. Next step: hand-label 50 real Apple Music reviews to evaluate on real data.
- Add a reranker (cross-encoder) on top of hybrid search.
- Multi-country comparison and alerting (e.g., Slack when a new release regresses).

## Project layout

```
reviewpulse/
  ingest.py     App Store RSS → Review objects
  store.py      SQLite storage (upsert, load)
  analytics.py  release health, regressions, NMF topics, release diff, search
  tools.py      tool functions + JSON schemas + argument validation
  semantic.py   embeddings + hybrid search with Reciprocal Rank Fusion
  llm.py        OpenAI-compatible chat client with retries
  llm_labels.py LLM-written topic names, validated, with fallback
  agent.py      tool-calling loop, citation check, no-LLM brief
  evaluation.py scoring and reporting for the agent eval
eval/           question set + run_eval.py CLI
app.py          Streamlit UI
tests/          33 pytest tests (see Testing)
scripts/        synthetic demo data generator
```
