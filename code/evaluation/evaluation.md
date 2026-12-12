# Independent Agent Evaluation Documentation & Status

## 1. Evaluation Architecture

The evaluation pipeline lives in `code/evaluation/main.py` and delegates all ground-truth checks to `IndependentPlanValidator` (`code/validator.py`), which queries the 8 SQLite databases directly and shares no runtime state or query helpers with the planning agent (`code/agent.py`, `code/data_tools.py`).

For each request in `dataset/marketing_requests.csv` (or `dataset/sample_marketing_requests.csv`), the evaluator inspects:
1. The generated prediction row in `output.csv`.
2. The persisted per-case agent execution trace (`code/traces/<case_id>.json`).
3. The authoritative SQLite tables and request parameters up to `as_of`.

## 2. Evaluation Categories & Verdict Methodology

Each case receives three category verdicts (`PASS`, `WARN`, `FAIL`) and an overall verdict (`FAIL` if any category fails; `WARN` if any category warns; `PASS` otherwise):

- **A. Evidence Retrieval**:
  - Checks that the agent trace invoked required tools (`get_campaign_brief`, `get_performance_by_scope`, and media/video/A-B tools when prompted).
  - Verifies every `source_id` in `evidence_refs_json` resolves to an authentic dataset record (`case_*`, `scope_*`, `delivery_*`, `outcome-report_*`, `secondary-report_*`, `ad-limit_*`, `ab-test_*`, `video-segment_*`, `ad_*`).
  - Enforces strict temporal cutoff (`reported_on <= as_of`, `effective_on <= as_of`, `delivery_date <= as_of`); any future-dated citation produces `FAIL`.
- **B. Comparison Reasoning**:
  - Independently recomputes pooled primary and secondary metrics (`CTR`, `CPC`, `CVR`, `CPA`, `net_value`, `secondary_rate_pct`) from SQLite and checks `decision_metrics_json` values and statuses (`confirmed`, `pending`, `unavailable`).
  - Verifies `analyzed` A/B `comparison_id`s exist in `ab_tests.sqlite` by `as_of`, and `proposed` test `fits_budget` agrees with `estimated_cost_usd <= available_for_test_usd`.
  - Optional Gemini LLM-as-a-Judge (`run_llm_judge`) evaluates narrative alignment, audience/window comparability, and creative claim grounding.
- **C. Decision Quality**:
  - Verifies Pydantic `CampaignPlanOutput` schema compliance, JSON array formatting, and finite non-negative numbers.
  - Confirms all funded `(ad_id, scope_id)` pairs belong to `case_id` and `campaign_id`, have `eligible == 1`, are not `peer` ads, have confirmed primary and passing secondary metrics, and respect `scope_max_spend_usd` and active `ad_limits`.
  - Verifies the budget invariant: `sum(allocation_usd) + unallocated_budget_usd == budget_usd`.

## 3. Automated Validation & Test Results (Pre-Live-Run)

- `pytest` suite (`code/tests/`): all deterministic unit, integration, budget optimizer (37/37 gold allocation match), independent validator (37/37 gold sample `PASS`), and mocked end-to-end tests pass.
- Live 500-case `output.csv` evaluation: **Pending `GEMINI_API_KEY`**. Once `python code/main.py` executes with a valid `GEMINI_API_KEY`, run `python code/evaluation/main.py` to overwrite this file with all 500 per-case verdicts.

## 4. Known Limitations

- Live Gemini LLM/VLM calls and the live LLM-as-a-Judge pass require `GEMINI_API_KEY` in the environment or `.env` file.
- Deterministic checks catch schema, cutoff, math, cap, and eligibility errors definitively, while semantic nuance in `rationale` and creative suggestions relies on the LLM-as-a-Judge pass when enabled.
