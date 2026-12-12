# Marketing Campaign Planner Agent & Evaluator

## Architecture

This solution implements an end-to-end multimodal tool-calling agent, deterministic optimization/validation layer, and independent evaluator powered by the Google Gemini API (`google-genai`):

- **`code/main.py`** — CLI runner that validates datasets, loads requests via `request_parser.py`, runs `CampaignPlannerAgent` concurrently, writes `output.csv`, validates it via `validator.py`, saves per-case traces under `code/traces/`, and writes token/cost metrics to `code/evaluation/usage_report.md`.
- **`code/agent.py`** — Multi-turn Gemini function-calling agent (`CampaignPlannerAgent`) with structured Pydantic JSON synthesis (`schemas.py`), deterministic constraint repair, and file logging (`code/logs/agent.log`).
- **`code/data_tools.py`** — Read-only SQLite + campaign brief query engine (`MarketingDataToolkit`) enforcing `reported_on <= as_of` and `effective_on <= as_of`, multi-delivery pooling, and tool wrappers.
- **`code/request_parser.py`** — Validated CSV request ingestion (`load_marketing_requests`), campaign brief parsing, and structured request context extraction.
- **`code/metrics.py`** — Deterministic funnel and financial calculations (`CTR`, `CPC`, `Conversion Rate`, `CPA`, `Revenue`, `ROAS`, `net_value`, secondary rate checks) with strict measured-zero vs. missing handling.
- **`code/budget_optimizer.py`** — Deterministic constrained fractional-knapsack allocator (`optimize_budget_allocation`) enforcing `total_allocated + unallocated == budget_usd`.
- **`code/comparison_engine.py`** — Deterministic A/B validity/confounding checks, scope comparability, candidate ranking, and proposed test budget/timeline feasibility analysis.
- **`code/vlm_inspector.py`** — Multimodal Gemini VLM inspector (`VLMCreativeInspector`) that natively inspects `.jpg` images and `.mp4` videos with disk caching in `code/cache/vlm_cache.json`.
- **`code/validator.py`** — Independent SQLite/CSV constraint & schema verification layer (`IndependentPlanValidator`, `validate_output_csv`) decoupled from the agent.
- **`code/evaluation/main.py`** — Independent evaluator assessing Evidence Retrieval, Comparison Reasoning, and Decision Quality (deterministic + Gemini LLM-as-a-Judge), writing `code/evaluation/evaluation.md`.
- **`code/usage_tracker.py`** — Thread-safe token & cost accumulator generating `code/evaluation/usage_report.md`.
- **`code/package_submission.py`** — Stages and verifies `code.zip` and `chat_transcript.zip` per `SUBMISSION.md`.
- **`code/tests/`** — Automated `pytest` suite covering all modules and phases.

## Installation & Environment Configuration

```bash
python -m pip install -r code/requirements.txt
```

Copy `code/.env.example` to `.env` (keep `.env` out of git and `code.zip`) and configure your Gemini API key and optional model overrides:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_AGENT_MODEL=gemini-3.5-flash-lite
GEMINI_VLM_MODEL=gemini-3.5-flash-lite
GEMINI_EVAL_MODEL=gemini-3.5-flash-lite
```

## Dataset Setup

Keep the supplied challenge files intact under `dataset/` (`marketing_requests.csv`, `sample_marketing_requests.csv`, `sample_output.csv`, `campaign_briefs/`, `media/`, and the 8 `.sqlite` databases). `code/main.py` validates all expected tables and columns automatically at startup.

## Execution Commands

### 1. Run Automated Test Suite

```bash
python -W error::ResourceWarning -m pytest code/tests -v
```

### 2. Validate on 37 Sample Requests (Verified 37/37 PASS)

```bash
python code/main.py --input dataset/sample_marketing_requests.csv --output sample_pred.csv --trace-dir code/sample_traces --resume
python code/evaluation/main.py --input dataset/sample_marketing_requests.csv --output sample_pred.csv --trace-dir code/sample_traces --gold dataset/sample_output.csv --report code/evaluation/sample_evaluation.md
```

### 3. Reproduce Full `output.csv` (500 Requests)

```bash
# Default --rpm 12 respects Free Tier RPM limits; use --rpm 0 --workers 8 for paid tiers.
python code/main.py --resume
```

### 4. Run Independent Evaluator on Full Dataset

```bash
python code/evaluation/main.py
```

### 5. Package Submission Archives

```bash
python code/package_submission.py --agent-trace-zip agent-trace.zip
```

## How Comparisons, Creative Inspection, and Nondeterminism Are Handled

- **A/B Comparisons**: `get_ab_tests` and `comparison_engine.py` pool multi-delivery arms, check spend parity and measurement windows, flag confounding, refuse to crown winners on pending arms, and evaluate `fits_budget` / `fits_deadline` on proposed tests.
- **Evaluator Reviews**: `code/evaluation/main.py` uses `IndependentPlanValidator` independently of the agent to audit Evidence Retrieval, Comparison Reasoning, and Decision Quality across every `case_id`.
- **Nondeterminism & Costs**: All SQLite queries, metrics, budget optimizations, and constraint checks are 100% deterministic. Gemini LLM/VLM calls use low temperature (`0.0`–`0.1`) and VLM caching, though minor narrative phrasing variations can occur across runs (`~$0.0084`/request on `gemini-3.5-flash-lite` in the 37-case validation run).

## Verified Results & Known Limitations

- **Tests**: `31 passed, 1 skipped` (`test_live_gemini_single_case_integration` skipped unless `GEMINI_API_KEY` is exported in the shell).
- **37-Sample Live Run**: `37/37 PASS` (`WARN=0`, `FAIL=0`) in `code/evaluation/sample_evaluation.md`, `37/37` exact allocation & unallocated match with `dataset/sample_output.csv`, total estimated cost `$0.3090`.
- **Limitations**: Live execution of `code/main.py`, VLM creative inspection, and the LLM-as-a-Judge evaluator requires `GEMINI_API_KEY`. On Free Tier keys (~12 RPM), use `--resume` across sessions if daily RPD quotas pause mid-run.
