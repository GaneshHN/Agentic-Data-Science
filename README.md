# Agentic Data Science — Marketing Campaign Strategy & Budget Optimization Agent

Solution for **HackerRank Orchestrate · December 2026: *"Are the Campaigns Working?"*** ([problem_statement.md](./problem_statement.md)).

An end-to-end multimodal tool-calling AI agent, deterministic performance/budget optimization engine, independent constraint validation layer, and hybrid evaluator built with Python and the **Google Gemini API (`google-genai`)**.

> **Demo Video**: Watch the narrated 1080p walkthrough covering setup, CLI usage, worked examples (`case_01` Starbucks & `case_32` CHAGEE), and all features in [`demo_walkthrough_with_voiceover.mp4`](./demo_walkthrough_with_voiceover.mp4).

---

## Key Capabilities

- **Consolidated `as_of`-Aware Evidence Retrieval** ([`code/data_tools.py`](./code/data_tools.py)): Queries 8 SQLite databases and 30 campaign briefs while strictly enforcing `reported_on <= as_of`, `effective_on <= as_of`, `delivery_date <= as_of`, latest snapshot selection, and multi-delivery pooling.
- **Request Understanding & Brief Parsing** ([`code/request_parser.py`](./code/request_parser.py)): Validates request CSVs (`500` scored, `37` sample) and extracts objectives, target audiences, eligible/ineligible placements, decision windows, and creative/A-B/test-feasibility requirements.
- **Deterministic Performance & Funnel Metrics** ([`code/metrics.py`](./code/metrics.py)): Computes `CTR`, `CPC`, `Conversion Rate`, `CPA`, `Revenue`, `ROAS`, `net_value`, and secondary limit checks with strict distinction between measured `0` and missing (`None`) values.
- **Constrained Budget Optimization Engine** ([`code/budget_optimizer.py`](./code/budget_optimizer.py)): Solves bounded fractional-knapsack allocation across `cost_per_outcome`, `max_confirmed_outcomes`, and `net_value`, enforcing eligibility, `scope_max_spend_usd`, active `ad_limits`, secondary limits, and the invariant `allocated + unallocated == budget_usd`.
- **Multimodal VLM Creative Inspector** ([`code/vlm_inspector.py`](./code/vlm_inspector.py)): Inspects local `.jpg` images (`60`) and `.mp4` videos (`28`) natively via Gemini multimodal models (`gemini-3.5-flash-lite`) with timestamped scene breakdowns and persistent caching in [`code/cache/vlm_cache.json`](./code/cache/vlm_cache.json).
- **Campaign & A/B Comparison Engine** ([`code/comparison_engine.py`](./code/comparison_engine.py)): Evaluates spend parity, measurement windows, confounding, and arm settlement sufficiency (`ab_tests.sqlite`), and checks proposed test budget/deadline feasibility.
- **Tool-Calling Reasoning Agent** ([`code/agent.py`](./code/agent.py)): Multi-turn Gemini function-calling orchestrator with thread-safe RPM rate limiting, Pydantic structured JSON synthesis ([`code/schemas.py`](./code/schemas.py)), deterministic constraint repair, and per-case JSON trace persistence.
- **Independent Validator & 3-Category Evaluator** ([`code/validator.py`](./code/validator.py), [`code/evaluation/main.py`](./code/evaluation/main.py)): Independently audits **Evidence Retrieval**, **Comparison Reasoning**, and **Decision Quality** against SQLite ground truth plus optional Gemini LLM-as-a-Judge.

---

## Verified Results

- **Automated Test Suite (`pytest`)**: **31 passed, 1 skipped** (`test_live_gemini_single_case_integration` skipped unless `GEMINI_API_KEY` is exported in the shell), zero `ResourceWarning`s.
- **Live 37-Sample Validation** ([`sample_pred.csv`](./sample_pred.csv), [`code/evaluation/sample_evaluation.md`](./code/evaluation/sample_evaluation.md)):
  - **Overall Verdicts**: **37/37 PASS** (`WARN=0`, `FAIL=0`)
  - **Category PASS Counts**: Evidence `37/37` | Comparison Reasoning `37/37` | Decision Quality `37/37`
  - **Gold Output Match**: Allocations `37/37` | Unallocated Budget `37/37`
  - **Measured Usage** ([`code/evaluation/usage_report.md`](./code/evaluation/usage_report.md)): `37` requests, `181` model calls, `3,121,775` tokens, estimated `$0.3090` (`$0.008352`/request).

---

## Repository Structure

```text
.
├── README.md                         # Project overview and usage guide
├── problem_statement.md              # Challenge contract and schema rules
├── SUBMISSION.md                     # Submission packaging checklist
├── AGENTS.md                         # Coding-agent rules and transcript format
├── agent_trace_instructions.md       # Session trace export guide
├── log.txt                           # Append-only development transcript
├── sample_pred.csv                   # Validated 37-sample agent predictions
├── code/
│   ├── main.py                       # CLI runner for generating output.csv
│   ├── agent.py                      # Gemini tool-calling agent + RateLimiter
│   ├── data_tools.py                 # SQLite/brief query toolkit
│   ├── request_parser.py             # CSV & brief parser + request context
│   ├── metrics.py                    # Funnel & financial metric formulas
│   ├── budget_optimizer.py           # Constrained budget allocation engine
│   ├── comparison_engine.py          # A/B validity & test feasibility engine
│   ├── vlm_inspector.py              # Multimodal Gemini image/video inspector
│   ├── validator.py                  # Independent SQLite & CSV validator
│   ├── schemas.py                    # Pydantic output models
│   ├── usage_tracker.py              # Thread-safe token & cost tracker
│   ├── package_submission.py         # Stages/verifies code.zip & chat_transcript.zip
│   ├── requirements.txt              # Python dependencies
│   ├── .env.example                  # Environment variable template
│   ├── README.md                     # Detailed technical & reproduction guide
│   ├── cache/vlm_cache.json          # Cached VLM media inspections
│   ├── sample_traces/                # Per-case JSON traces for 37 sample cases
│   ├── evaluation/
│   │   ├── main.py                   # Independent deterministic + LLM evaluator
│   │   ├── evaluation.md             # Evaluation methodology / full-run verdicts
│   │   ├── sample_evaluation.md      # 37/37 PASS sample evaluation report
│   │   ├── usage_report.md           # Token usage & cost report
│   │   └── usage_stats.json          # Structured token usage metrics
│   └── tests/                        # Unit, integration, and end-to-end pytest suite
└── dataset/                          # Challenge CSVs, 30 briefs, 88 media files, 8 SQLite DBs
```

---

## Setup & Usage

### 1. Install Dependencies

```bash
python -m pip install -r code/requirements.txt
```

### 2. Configure Gemini API Key

Copy [`code/.env.example`](./code/.env.example) to `.env` at the repository root (never commit `.env`):

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_AGENT_MODEL=gemini-3.5-flash-lite
GEMINI_VLM_MODEL=gemini-3.5-flash-lite
GEMINI_EVAL_MODEL=gemini-3.5-flash-lite
```

### 3. Run Automated Tests

```bash
python -W error::ResourceWarning -m pytest code/tests -v
```

### 4. Validate on the 37 Sample Requests

```bash
python code/main.py --input dataset/sample_marketing_requests.csv --output sample_pred.csv --trace-dir code/sample_traces --resume
python code/evaluation/main.py --input dataset/sample_marketing_requests.csv --output sample_pred.csv --trace-dir code/sample_traces --gold dataset/sample_output.csv --report code/evaluation/sample_evaluation.md
```

### 5. Run Full 500-Request Scored Dataset & Evaluator

```bash
# Generates output.csv at repo root, code/traces/*.json, and code/evaluation/usage_report.md
# Default --rpm 12 stays within Free Tier RPM limits; use --rpm 0 --workers 8 on a paid tier.
python code/main.py --resume

# Runs independent audit + LLM judge across all 500 rows -> code/evaluation/evaluation.md
python code/evaluation/main.py
```

### 6. Package Submission Archives

Follow [`SUBMISSION.md`](./SUBMISSION.md) and [`agent_trace_instructions.md`](./agent_trace_instructions.md) to export `agent-trace.zip`, then run:

```bash
python code/package_submission.py --agent-trace-zip agent-trace.zip
```

---

## Dataset & Output Contract

- **Inputs** ([`dataset/`](./dataset/)): [`marketing_requests.csv`](./dataset/marketing_requests.csv) (`500` scored requests), [`sample_marketing_requests.csv`](./dataset/sample_marketing_requests.csv) (`37` samples), [`sample_output.csv`](./dataset/sample_output.csv), `30` markdown briefs in [`dataset/campaign_briefs/`](./dataset/campaign_briefs/), `88` media files (`60` `.jpg`, `28` `.mp4`) in [`dataset/media/`](./dataset/media/), and `8` SQLite databases (`ads.sqlite`, `case_scopes.sqlite`, `ad_limits.sqlite`, `delivery_report.sqlite`, `outcome_reports.sqlite`, `secondary_reports.sqlite`, `ab_tests.sqlite`, `video_segment_metrics.sqlite`).
- **Output Schema** ([`dataset/output_json.md`](./dataset/output_json.md)):

```text
case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale
```
