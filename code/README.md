# Marketing Campaign Planner Agent & Evaluator

## Architecture

This solution implements an end-to-end multimodal tool-calling agent and hybrid evaluator powered by the Google Gemini API (`google-genai`):

- **`code/main.py`** — CLI runner that loads requests from `dataset/marketing_requests.csv` (or `dataset/sample_marketing_requests.csv`), runs the Gemini tool-calling agent concurrently across cases, writes `output.csv`, persists per-case execution traces under `code/traces/`, and writes token/cost metrics to `code/evaluation/usage_report.md`.
- **`code/agent.py`** — Multi-turn Gemini function-calling agent (`CampaignPlannerAgent`) that queries briefs, scope eligibility, delivery/outcome/secondary snapshots up to `as_of`, A/B comparisons, video segment metrics, and VLM media inspections, followed by structured Pydantic JSON synthesis (`schemas.py`) and deterministic constraint repair.
- **`code/data_tools.py`** — Read-only SQLite + campaign brief query engine (`MarketingDataToolkit`) enforcing `reported_on <= as_of` and `effective_on <= as_of`, multi-delivery pooling, and deterministic allocation/budget/cap/metric verification.
- **`code/metrics.py`** — Deterministic funnel and financial calculations (`CTR`, `CPC`, `Conversion Rate`, `CPA`, `Revenue`, `ROAS`, `net_value`, secondary rate checks) with strict zero vs. missing handling.
- **`code/request_parser.py`** — Validated CSV request ingestion (`load_marketing_requests`), campaign brief parsing, and structured request context extraction.
- **`code/comparison_engine.py`** — Deterministic A/B validity/confounding checks, scope comparability, candidate ranking, and proposed test budget/timeline feasibility analysis.
- **`code/tests/`** — Unit and integration test suite covering Phases 2–8 (`python -m unittest discover -s code/tests -v`).
- **`code/vlm_inspector.py`** — Multimodal Gemini VLM inspector (`VLMCreativeInspector`) that natively inspects `.jpg` images and `.mp4` videos (with timestamped scene breakdowns) and caches results in `code/cache/vlm_cache.json`.
- **`code/usage_tracker.py`** — Thread-safe token & cost accumulator generating `code/evaluation/usage_report.md`.
- **`code/evaluation/main.py`** — Whole-agent evaluator combining deterministic SQLite/temporal/math/constraint audits with a Gemini LLM-as-a-Judge pass, writing one verdict per `case_id` to `code/evaluation/evaluation.md`.

## Setup

```bash
python -m pip install -r code/requirements.txt
```

Set your Gemini API key in an environment variable or `.env` file (see `code/.env.example`):

```bash
export GEMINI_API_KEY="your_api_key_here"
```

## Reproduce `output.csv`

Run the full 500-case dataset from the repository root:

```bash
python code/main.py
```

### Sample Validation (37 Worked Cases)

```bash
python code/main.py --input dataset/sample_marketing_requests.csv --output sample_pred.csv --trace-dir code/sample_traces
python code/evaluation/main.py --input dataset/sample_marketing_requests.csv --output sample_pred.csv --trace-dir code/sample_traces --gold dataset/sample_output.csv --report code/evaluation/sample_evaluation.md
```

## Run Evaluator on Full Dataset

```bash
python code/evaluation/main.py
```

## How Comparisons, Creative Inspection, and Nondeterminism Are Handled

- **A/B Comparisons**: `get_ab_tests` retrieves comparisons reported by `as_of`, pools deliveries per arm, and computes arm-level primary and secondary metrics. The agent uses `status: "analyzed"` for completed comparisons and `status: "proposed"` when additional evidence is requested or needed, checking `estimated_cost_usd <= available_for_test_usd` and deadline feasibility when specified.
- **Evaluator Reviews**: `code/evaluation/main.py` checks (1) **Evidence** (required tool calls in traces, valid `source_id`s, zero `> as_of` temporal leakage), (2) **Reasoning** (exact metric values/statuses, A/B consistency, LLM-as-a-Judge grounding), and (3) **Decision** (eligibility, scope/ad caps, budget reconciliation, secondary limit compliance).
- **Nondeterminism**: All SQLite metric calculations and constraint checks are 100% deterministic. LLM/VLM calls use low temperature (`0.0`–`0.1`) and disk-cached VLM inspections, though minor phrasing variations in `rationale` and LLM-judge notes can still occur across runs.
