# Token Usage and Cost Report

## Execution Status

- **Run Status**: **Pending live `GEMINI_API_KEY` execution** (no fabricated token counts or costs are reported).
- **Configured Provider**: Google Gemini API (`google-genai`)
- **Configured Models**:
  - Agent & Structured Synthesis: `gemini-2.5-flash` (`GEMINI_AGENT_MODEL`)
  - Multimodal VLM Creative Inspector: `gemini-2.5-flash` (`GEMINI_VLM_MODEL`)
  - Evaluator LLM Judge: `gemini-2.5-flash` (`GEMINI_EVAL_MODEL`)
- **Measured Live API Calls**: `0`
- **Measured Input Tokens**: `0`
- **Measured Output + Thinking Tokens**: `0`
- **Measured Total Tokens**: `0`
- **Average Tokens per Request**: Unavailable until live run completes
- **Estimated Total Cost (USD)**: Unavailable until live run completes
- **Estimated Cost per Request (USD)**: Unavailable until live run completes

## Cost Estimation Methodology

When `python code/main.py` executes against `dataset/marketing_requests.csv` (500 requests), `UsageTracker` (`code/usage_tracker.py`) records exact `usage_metadata` token counts from every Gemini API response across `agent` and `vlm_creative` phases and automatically overwrites this file with measured token totals and estimated USD costs using the configured per-1M-token rates in `code/usage_tracker.py`.
