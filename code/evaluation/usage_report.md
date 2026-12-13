# Token Usage and Cost Report

- **Requests Processed**: 500
- **Total Model Calls**: 1021
- **Total Input Tokens**: 9,259,460
- **Total Output + Thinking Tokens**: 681,359
- **Total Tokens**: 9,940,819
- **Average Tokens per Request**: 19,881.6
- **Estimated Total Cost (USD)**: $1.4329
- **Estimated Cost per Request (USD)**: $0.002866

## Per-Model Breakdown

| Provider | Model | Calls | Input Tokens | Cached Input | Output + Thinking Tokens | Total Tokens | Estimated Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Google Gemini API | `gemini-3.1-flash-lite` | 493 | 4,371,958 | 799,069 | 233,417 | 4,605,375 | $0.4586 |
| Google Gemini API | `gemini-3.5-flash-lite` | 491 | 4,586,583 | 1,102,188 | 418,301 | 5,004,884 | $0.5268 |
| Google Gemini API | `gemini-3.8-flash` | 16 | 137,321 | 4,044 | 11,238 | 148,559 | $0.0682 |
| Google Gemini API | `gemini-4-hydrogen` | 21 | 163,598 | 8,268 | 18,403 | 182,001 | $0.3792 |

## Breakdown by Pipeline Phase

| Phase | Model | Calls | Input Tokens | Output + Thinking Tokens | Total Tokens | Estimated Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `agent` | `gemini-3.1-flash-lite` | 438 | 4,283,130 | 204,756 | 4,487,886 | $0.4383 |
| `agent` | `gemini-3.5-flash-lite` | 446 | 4,508,109 | 393,784 | 4,901,893 | $0.5093 |
| `agent` | `gemini-3.8-flash` | 14 | 134,620 | 8,745 | 143,365 | $0.0612 |
| `agent` | `gemini-4-hydrogen` | 18 | 159,484 | 11,044 | 170,528 | $0.3005 |
| `vlm_creative` | `gemini-3.1-flash-lite` | 55 | 88,828 | 28,661 | 117,489 | $0.0203 |
| `vlm_creative` | `gemini-3.5-flash-lite` | 45 | 78,474 | 24,517 | 102,991 | $0.0175 |
| `vlm_creative` | `gemini-3.8-flash` | 2 | 2,701 | 2,493 | 5,194 | $0.0070 |
| `vlm_creative` | `gemini-4-hydrogen` | 3 | 4,114 | 7,359 | 11,473 | $0.0787 |

## Pricing Assumptions

Costs are estimated from public Gemini API standard per-1M-token rates configured in `usage_tracker.py`.
