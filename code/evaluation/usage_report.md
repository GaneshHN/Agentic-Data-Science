# Token Usage and Cost Report

- **Requests Processed**: 37
- **Total Model Calls**: 186
- **Total Input Tokens**: 3,013,788
- **Total Output + Thinking Tokens**: 189,871
- **Total Tokens**: 3,203,659
- **Average Tokens per Request**: 86,585.4
- **Estimated Total Cost (USD)**: $0.3154
- **Estimated Cost per Request (USD)**: $0.008523

## Per-Model Breakdown

| Provider | Model | Calls | Input Tokens | Cached Input | Output + Thinking Tokens | Total Tokens | Estimated Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Google Gemini API | `gemini-3.5-flash` | 7 | 129,639 | 45,621 | 13,202 | 142,841 | $0.0596 |
| Google Gemini API | `gemini-3.5-flash-lite` | 179 | 2,884,149 | 1,147,782 | 176,669 | 3,060,818 | $0.2558 |

## Breakdown by Pipeline Phase

| Phase | Model | Calls | Input Tokens | Output + Thinking Tokens | Total Tokens | Estimated Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `agent` | `gemini-3.5-flash` | 6 | 128,494 | 11,986 | 140,480 | $0.0562 |
| `agent` | `gemini-3.5-flash-lite` | 164 | 2,862,321 | 170,691 | 3,033,012 | $0.2512 |
| `vlm_creative` | `gemini-3.5-flash` | 1 | 1,145 | 1,216 | 2,361 | $0.0034 |
| `vlm_creative` | `gemini-3.5-flash-lite` | 15 | 21,828 | 5,978 | 27,806 | $0.0046 |

## Pricing Assumptions

Costs are estimated from public Gemini API standard per-1M-token rates configured in `usage_tracker.py`.
