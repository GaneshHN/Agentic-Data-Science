# Agentic-Data-Science

A lightweight, data-driven marketing campaign agent that evaluates ads and recommends
how to allocate a client's budget across platforms and placements. It uses historical
performance to make transparent recommendations and does not require an API key or
third-party dependencies.

## Input data

The campaign CSV must contain these columns:

`platform,placement,ad_id,impressions,clicks,conversions,spend,revenue`

Each row represents an ad's performance for a reporting period. Numeric values must
be non-negative, and clicks/conversions cannot exceed impressions/clicks.

Create a client requirements JSON file, for example:

```json
{
  "budget": 10000,
  "objective": "revenue",
  "target_roas": 2.5,
  "max_cpa": 80,
  "allowed_platforms": ["Search", "Social"],
  "allowed_placements": ["Top", "Feed"],
  "min_channel_budget": 500,
  "max_channel_budget": 6000
}
```

`budget` is required. `objective` can be `revenue` (the default) or `conversions`.
Performance targets and allowlists are optional. If no allowed channel satisfies
performance targets, the agent reports that and allocates across the allowed channels
using the objective. Per-channel minimum and maximum budget limits are optional; the
requested budget must be feasible under those limits.

## Run

```sh
python marketing_agent.py campaign.csv requirements.json
```

The JSON result contains per-ad CTR, conversion rate, CPA and ROAS; recommended
platform/placement allocations; and estimated revenue and conversions. Write the
result to a file with `--output result.json`.

Run the test suite with:

```sh
python -m unittest discover -s tests
```
