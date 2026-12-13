"""Thread-safe Gemini token usage and cost tracking."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


# Standard Gemini API pricing per 1M tokens (USD). Update if using different tiers.
DEFAULT_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gemini-4-hydrogen": {"input": 1.25, "cached_input": 0.125, "output": 10.00},
    "gemini-3.8-flash": {"input": 0.30, "cached_input": 0.03, "output": 2.50},
    "gemini-3.7-flash": {"input": 0.30, "cached_input": 0.03, "output": 2.50},
    "gemini-3.5-flash-lite": {"input": 0.10, "cached_input": 0.01, "output": 0.40},
    "gemini-3.5-flash": {"input": 0.30, "cached_input": 0.03, "output": 2.50},
    "gemini-3.1-flash-lite": {"input": 0.10, "cached_input": 0.01, "output": 0.40},
    "gemini-2.5-flash": {"input": 0.30, "cached_input": 0.03, "output": 2.50},
    "gemini-2.5-flash-lite": {"input": 0.10, "cached_input": 0.01, "output": 0.40},
    "gemini-2.5-pro": {"input": 1.25, "cached_input": 0.125, "output": 10.00},
    "gemini-2.0-flash": {"input": 0.10, "cached_input": 0.025, "output": 0.40},
}


@dataclass
class ModelUsage:
    calls: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    total_tokens: int = 0

    def add(
        self,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
        thoughts_tokens: int = 0,
        total_tokens: Optional[int] = None,
    ) -> None:
        self.calls += 1
        self.input_tokens += input_tokens
        self.cached_tokens += cached_tokens
        self.output_tokens += output_tokens
        self.thoughts_tokens += thoughts_tokens
        if total_tokens is not None and total_tokens > 0:
            self.total_tokens += total_tokens
        else:
            self.total_tokens += input_tokens + output_tokens + thoughts_tokens


def _lookup_pricing(model: str) -> dict[str, float]:
    lower = model.lower()
    for key, price in DEFAULT_PRICING_PER_1M.items():
        if key in lower:
            return price
    return DEFAULT_PRICING_PER_1M["gemini-2.5-flash"]


def estimate_cost_usd(model: str, usage: ModelUsage) -> float:
    pricing = _lookup_pricing(model)
    billable_non_cached_in = max(0, usage.input_tokens - usage.cached_tokens)
    # Thinking tokens are billed as output tokens in Gemini API.
    billable_out = usage.output_tokens + usage.thoughts_tokens
    cost = (
        (billable_non_cached_in / 1_000_000.0) * pricing["input"]
        + (usage.cached_tokens / 1_000_000.0) * pricing["cached_input"]
        + (billable_out / 1_000_000.0) * pricing["output"]
    )
    return cost


@dataclass
class UsageTracker:
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    by_phase_model: dict[tuple[str, str], ModelUsage] = field(default_factory=dict)
    requests_count: int = 0

    def record_response(self, phase: str, model: str, response: Any) -> dict[str, int]:
        meta = getattr(response, "usage_metadata", None)
        if meta is None:
            return {"calls": 1, "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0}
        in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
        cached_tok = int(getattr(meta, "cached_content_token_count", 0) or 0)
        thoughts_tok = int(getattr(meta, "thoughts_token_count", 0) or 0)
        tot_tok = int(getattr(meta, "total_token_count", 0) or 0)
        with self._lock:
            key = (phase, model)
            if key not in self.by_phase_model:
                self.by_phase_model[key] = ModelUsage()
            self.by_phase_model[key].add(
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_tokens=cached_tok,
                thoughts_tokens=thoughts_tok,
                total_tokens=tot_tok,
            )
        return {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cached_tokens": cached_tok,
            "thoughts_tokens": thoughts_tok,
            "total_tokens": tot_tok or (in_tok + out_tok + thoughts_tok),
        }

    def set_requests_count(self, count: int) -> None:
        with self._lock:
            self.requests_count = count

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            rows = []
            for (phase, model), usage in sorted(self.by_phase_model.items()):
                rows.append({
                    "phase": phase,
                    "provider": "Google Gemini API",
                    "model": model,
                    "calls": usage.calls,
                    "input_tokens": usage.input_tokens,
                    "cached_tokens": usage.cached_tokens,
                    "output_tokens": usage.output_tokens,
                    "thoughts_tokens": usage.thoughts_tokens,
                    "total_tokens": usage.total_tokens,
                    "estimated_cost_usd": round(estimate_cost_usd(model, usage), 6),
                })
            return {"requests_count": self.requests_count, "breakdown": rows}

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def load_and_merge_json(self, path: Path) -> None:
        if not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        with self._lock:
            if data.get("requests_count"):
                self.requests_count = max(self.requests_count, int(data["requests_count"]))
            for row in data.get("breakdown", []):
                key = (row["phase"], row["model"])
                if key not in self.by_phase_model:
                    self.by_phase_model[key] = ModelUsage()
                u = self.by_phase_model[key]
                u.calls += int(row.get("calls", 0))
                u.input_tokens += int(row.get("input_tokens", 0))
                u.cached_tokens += int(row.get("cached_tokens", 0))
                u.output_tokens += int(row.get("output_tokens", 0))
                u.thoughts_tokens += int(row.get("thoughts_tokens", 0))
                u.total_tokens += int(row.get("total_tokens", 0))

    def render_markdown_report(self) -> str:
        data = self.to_dict()
        reqs = max(1, data["requests_count"])
        breakdown = data["breakdown"]

        # Aggregate by model across phases
        by_model: dict[str, ModelUsage] = {}
        for row in breakdown:
            m = row["model"]
            if m not in by_model:
                by_model[m] = ModelUsage()
            u = by_model[m]
            u.calls += row["calls"]
            u.input_tokens += row["input_tokens"]
            u.cached_tokens += row["cached_tokens"]
            u.output_tokens += row["output_tokens"]
            u.thoughts_tokens += row["thoughts_tokens"]
            u.total_tokens += row["total_tokens"]

        tot_calls = sum(u.calls for u in by_model.values())
        tot_in = sum(u.input_tokens for u in by_model.values())
        tot_out = sum(u.output_tokens + u.thoughts_tokens for u in by_model.values())
        tot_tok = sum(u.total_tokens for u in by_model.values())
        tot_cost = sum(estimate_cost_usd(m, u) for m, u in by_model.items())

        lines = [
            "# Token Usage and Cost Report",
            "",
            f"- **Requests Processed**: {data['requests_count']}",
            f"- **Total Model Calls**: {tot_calls}",
            f"- **Total Input Tokens**: {tot_in:,}",
            f"- **Total Output + Thinking Tokens**: {tot_out:,}",
            f"- **Total Tokens**: {tot_tok:,}",
            f"- **Average Tokens per Request**: {tot_tok / reqs:,.1f}",
            f"- **Estimated Total Cost (USD)**: ${tot_cost:.4f}",
            f"- **Estimated Cost per Request (USD)**: ${tot_cost / reqs:.6f}",
            "",
            "## Per-Model Breakdown",
            "",
            "| Provider | Model | Calls | Input Tokens | Cached Input | Output + Thinking Tokens | Total Tokens | Estimated Cost (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for model, u in sorted(by_model.items()):
            out_all = u.output_tokens + u.thoughts_tokens
            cost = estimate_cost_usd(model, u)
            lines.append(
                f"| Google Gemini API | `{model}` | {u.calls} | {u.input_tokens:,} | {u.cached_tokens:,} | {out_all:,} | {u.total_tokens:,} | ${cost:.4f} |"
            )

        lines.extend([
            "",
            "## Breakdown by Pipeline Phase",
            "",
            "| Phase | Model | Calls | Input Tokens | Output + Thinking Tokens | Total Tokens | Estimated Cost (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in breakdown:
            out_all = row["output_tokens"] + row["thoughts_tokens"]
            lines.append(
                f"| `{row['phase']}` | `{row['model']}` | {row['calls']} | {row['input_tokens']:,} | {out_all:,} | {row['total_tokens']:,} | ${row['estimated_cost_usd']:.4f} |"
            )

        lines.extend([
            "",
            "## Pricing Assumptions",
            "",
            "Costs are estimated from public Gemini API standard per-1M-token rates configured in `usage_tracker.py`.",
        ])
        return "\n".join(lines) + "\n"
