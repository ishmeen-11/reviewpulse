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
| **Ingest** reviews for any app and country | Apple's public RSS feed (up to 500 most recent reviews), stored in SQLite locally or PostgreSQL when deployed, so data builds up across runs |
| **Streaming pipeline** | Kafka producer (Kubernetes CronJob) → topic with 3 partitions → consumer group writing to Postgres; idempotent upserts, offsets committed only after the DB transaction, dead-letter topic for bad messages |
| **Deployment** | One Docker image; Docker Compose for one machine; Kubernetes manifests (StatefulSets, Deployments, CronJob, probes, resource limits) tested on a real cluster in CI |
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
    I --> DB[(SQLite or Postgres<br/>store.py)]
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

## Production pipeline (Kafka, Postgres, Kubernetes)

```mermaid
flowchart LR
    CJ[CronJob<br/>fetch-reviews, every 6h] -->|produce| K[(Kafka topic<br/>reviews, 3 partitions)]
    K --> C1[consumer pod 1]
    K --> C2[consumer pod 2]
    C1 --> PG[(Postgres<br/>StatefulSet + PVC)]
    C2 --> PG
    K -. bad messages .-> DLQ[(reviews.dlq)]
    PG --> APP[Streamlit app<br/>Deployment x2 + Service]
```

**Why a stream?** The fetcher and the database are decoupled: the CronJob finishes in seconds even
if Postgres is slow or restarting, because Kafka buffers. Writes scale out by adding consumer replicas
(up to the number of partitions).

**Delivery guarantees** (`reviewpulse/stream.py`):
- Producer uses `acks="all"` with retries, and keys each message by `app:country:review_id`, so all
  versions of one review land on the same partition, in order.
- Consumer has auto-commit **off**. It writes each batch in **one Postgres transaction** and commits
  Kafka offsets **only after** the transaction succeeds. If a pod dies in between, Kafka redelivers
  the batch (at-least-once).
- The upsert (`INSERT ... ON CONFLICT DO UPDATE`) is idempotent, so a redelivered message overwrites
  the same row: the end state is the same as exactly-once.
- Malformed messages (bad JSON, missing fields, rating outside 1-5) go to `reviews.dlq` instead of
  crashing the consumer or blocking the partition.
- On `SIGTERM` (a rolling update or scale-down), the consumer finishes its batch and commits before exiting.

**Kubernetes details** (`k8s/`): Postgres and Kafka are StatefulSets with PersistentVolumeClaims;
the app has readiness/liveness probes on Streamlit's health endpoint, zero-downtime rolling updates
and `ClientIP` session affinity (each Streamlit session lives in one pod); every pod has CPU/memory
requests and limits and runs as a non-root user; credentials come from a Secret and
`DATABASE_URL` is assembled from it with `$(VAR)` expansion.

### Run the full stack

```bash
# Option A: Docker Compose (one machine)
docker compose up --build            # then open http://localhost:8501 → "Stored (pipeline)"
docker compose up --scale consumer=3 # 3 consumers share the 3 partitions

# Option B: Kubernetes (Docker Desktop's built-in cluster, minikube or kind)
docker build -t reviewpulse:latest .
kubectl apply -k k8s/
kubectl -n reviewpulse get pods -w
kubectl -n reviewpulse port-forward svc/app 8501:80   # open http://localhost:8501
kubectl -n reviewpulse create job --from=cronjob/fetch-reviews fetch-now   # fetch right away
```

CLI (used by the containers, also handy locally):
`python -m reviewpulse.cli {ingest,produce,consume,create-topics,count}`.

## Run it locally

```bash
git clone https://github.com/ishmeen-11/reviewpulse && cd reviewpulse
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q                 # unit tests, no API key, network, Kafka or Postgres needed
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

CI (GitHub Actions) runs three jobs on every push:
- **unit**: 47 tests on Python 3.10, 3.11 and 3.12, with no network, API key, Kafka or Postgres
- **integration**: a real Postgres and a real Kafka broker; checks upserts, that a failed batch rolls back
  completely, and end-to-end Kafka → Postgres with every message sent twice plus a poison message
  (expects no duplicates and one dead-lettered message)
- **kubernetes**: builds the image, starts a kind cluster, deploys `k8s/`, waits for every component,
  checks the 595 demo reviews flowed producer → Kafka → consumer → Postgres, and hits the app's health
  check through its Service

Unit tests cover:
- ingest parsing and pagination with a fake HTTP session; SQLite upsert idempotency
- regression detection catches the planted bad release and ignores stable ones
- tool argument validation (bad types, out-of-range values, unknown tools)
- agent loop with a scripted fake LLM: tool use, step budget, fallback, invented citations removed
- the real HTTP client against a local fake OpenAI-compatible server: tool-call message format,
  retries on 503, no retry on 401, honoring the provider's "retry after" time on 429
- hybrid search finds synonyms that keyword search misses (with a toy encoder)
- the streaming consumer with fake Kafka clients: offsets are not committed when the DB write fails,
  redelivered batches don't duplicate rows, the latest edit of a review wins, poison messages go to the DLQ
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

- The RSS feed only returns ~500 recent reviews per app per country. The 6-hourly CronJob plus
  idempotent upserts builds history over time.
- Single-node Kafka and Postgres keep the demo cheap; production would run 3 brokers (replication
  factor 3, `min.insync.replicas=2`) and managed Postgres with backups.
- The evaluation set is synthetic. Next step: hand-label 50 real Apple Music reviews to evaluate on real data.
- Add a reranker (cross-encoder) on top of hybrid search.
- Multi-country comparison and alerting (e.g., Slack when a new release regresses).
- Autoscale consumers on Kafka consumer lag (e.g., KEDA) instead of a fixed replica count.

## Project layout

```
reviewpulse/
  ingest.py     App Store RSS → Review objects
  store.py      SQLite / Postgres storage behind one interface (idempotent upsert, load)
  stream.py     Kafka producer + consumer: batching, offset commits, dead-letter topic
  cli.py        entry points for the containers (ingest, produce, consume, create-topics)
  analytics.py  release health, regressions, NMF topics, release diff, search
  tools.py      tool functions + JSON schemas + argument validation
  semantic.py   embeddings + hybrid search with Reciprocal Rank Fusion
  llm.py        OpenAI-compatible chat client with retries
  llm_labels.py LLM-written topic names, validated, with fallback
  agent.py      tool-calling loop, citation check, no-LLM brief
  evaluation.py scoring and reporting for the agent eval
eval/           question set + run_eval.py CLI
app.py          Streamlit UI
tests/          pytest suite (unit + Postgres/Kafka integration, see Testing)
k8s/            Kubernetes manifests (kubectl apply -k k8s/)
Dockerfile, docker-compose.yml
scripts/        synthetic demo data generator
```
