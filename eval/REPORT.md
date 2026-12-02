# ReviewPulse agent evaluation

Model: `openai/gpt-oss-120b` · 24 questions on the synthetic demo dataset (known ground truth).

| Metric | Value |
|---|---|
| Tool-selection accuracy | 100.0% |
| Answer accuracy (all questions) | 100.0% |
| Answer accuracy (questions the LLM answered) | 100.0% |
| Citation precision (verified / cited) | 100.0% |
| Evidence questions with a verified citation | 60.0% |
| Correct abstention on unanswerable questions | 100.0% |
| Avg tool calls per question | 1.58 |
| Latency p50 / p95 | 8.09s / 21.39s |
| Fallback rate (LLM unavailable after retries) | 0.0% |
| Questions retried after rate limiting | 0 |

**Answer accuracy by category:** abstain 100.0%, evidence 100.0%, issues 100.0%, metric 100.0%, regression 100.0%, root_cause 100.0%

## Failures

None.
