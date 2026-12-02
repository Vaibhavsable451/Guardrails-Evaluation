# Guardrails-Evaluation

## ORCA AI Layer: LLM Triage Assistant

Offline case-note triage with schema validation, safety guardrails, provider
fallback, cost tracking, and evaluation. The deterministic fake LLM means no
API key or network access is needed to run triage.

## Quickstart

Requires Python 3.11 or later in the Python 3 series. From the project root:

```powershell
python -m pip install -e ".[app]"
python -m unittest discover -s tests -v
python -m orca_triage.eval
python -m orca_triage triage --case-id C-1 --note "Client requests a routine follow-up."
python -m streamlit run orca_triage/streamlit_app.py
```

The CLI appends an audit record to `orca-audit.jsonl`; use `--audit-path` to
choose a different destination. Add `--prompt-version v2` to use the alternate
triage prompt. The Streamlit app accepts a case ID and note in a browser form.

## Project layout

| File | Purpose |
|---|---|
| `orca_triage/provider.py` | Deterministic fake provider implementing the assignment contract. |
| `orca_triage/client.py` | Primary retries, fallback, token usage, and provider-based cost tracking. |
| `orca_triage/triage.py` | Structured output validation, corrective retry, safety guardrails, and audit records. |
| `orca_triage/langchain_adapter.py` | Adapts the existing client to LangChain's chat-model interface. |
| `orca_triage/langgraph_pipeline.py` | Runs triage in LangGraph and routes results requiring review to a human-review status. |
| `orca_triage/streamlit_app.py` | Streamlit browser UI for case triage and audit display. |
| `orca_triage/eval.py` | Offline v1/v2 evaluation over the 10 labeled cases. |
| `tests/` | Focused guardrail, retry, fallback, and LangGraph tests. |
| `DESIGN_DECISIONS.md` | Design decisions grounded in this implementation. |

LangChain, LangGraph, and Streamlit are installed through the optional `app`
dependency group. The fake provider remains local; the adapter does not call an
external model.

## Provider and safety behavior

| Provider | Failure rate | Malformed rate | Input / 1M tokens | Output / 1M tokens |
|---|---:|---:|---:|---:|
| `orca-primary` | 0.15 | 0.05 | $3.00 | $15.00 |
| `orca-fallback` | 0.02 | 0.25 | $0.50 | $1.50 |

The primary gets two attempts total with exponential backoff; the fallback gets
one attempt. Seeds 28 and 4 make the eval reproducible and exercise fallback
behavior. Successful responses, including malformed ones, count toward token
usage and cost. Transient failures are recorded with zero token usage.

Triage validates JSON fields and allowed vocabularies, then retries an invalid
or guardrail-violating response once. Critical predictions always require human
review. Fallback-served results and any result affected by the disallowed-term
guardrail also require review. If providers are exhausted or output remains
invalid, triage returns a High-tier, zero-confidence, human-review fail-safe.
The CLI writes audit records as JSONL; the Streamlit app displays its audit
record in the page.

## Evaluation notes

`python -m orca_triage.eval` reports tier agreement, Critical false-negative
rate, cost per case, fallback usage, and per-case predictions for both prompts.
With the specified fake provider, each version currently agrees on 5 of 10
tiers, has 0 Critical false negatives across 2 Critical cases, and uses one
fallback response. Average cost is about $0.0004606 per case for v1 and
$0.00050415 for v2.

The prompt versions are materially different, but the fake provider classifies
from note substrings and ignores prompt wording. Identical tier predictions are
therefore a limitation of the required simulator, not evidence that the prompts
would behave identically with a real model.
