"""Deterministic marketing performance & financial metric calculations (Phase 5)."""

from __future__ import annotations

from typing import Any, Optional


def safe_divide(numerator: Optional[float], denominator: Optional[float]) -> Optional[float]:
    """Divide numerator by denominator, returning None when missing or zero denominator."""
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def compute_ctr(clicks: Optional[int], impressions: Optional[int]) -> Optional[float]:
    """Click-through rate as a ratio (Clicks / Impressions), or None if unavailable/zero impressions."""
    val = safe_divide(clicks, impressions)
    return round(val, 6) if val is not None else None


def compute_ctr_pct(clicks: Optional[int], impressions: Optional[int]) -> Optional[float]:
    """Click-through rate as a percentage (0-100), or None if unavailable/zero impressions."""
    val = safe_divide(clicks, impressions)
    return round(val * 100.0, 4) if val is not None else None


def compute_cpc(cost_usd: Optional[float], clicks: Optional[int]) -> Optional[float]:
    """Cost per click (Cost / Clicks), or None if unavailable/zero clicks."""
    val = safe_divide(cost_usd, clicks)
    return round(val, 4) if val is not None else None


def compute_conversion_rate(conversions: Optional[int], clicks: Optional[int]) -> Optional[float]:
    """Conversion rate as a ratio (Conversions / Clicks), or None if unavailable/zero clicks."""
    val = safe_divide(conversions, clicks)
    return round(val, 6) if val is not None else None


def compute_conversion_rate_pct(conversions: Optional[int], clicks: Optional[int]) -> Optional[float]:
    """Conversion rate as a percentage (0-100), or None if unavailable/zero clicks."""
    val = safe_divide(conversions, clicks)
    return round(val * 100.0, 4) if val is not None else None


def compute_cpa(cost_usd: Optional[float], conversions: Optional[int]) -> Optional[float]:
    """Cost per acquisition/outcome (Cost / Conversions), or None if unavailable/zero conversions."""
    val = safe_divide(cost_usd, conversions)
    return round(val, 2) if val is not None else None


def compute_revenue(
    conversions: Optional[int],
    outcome_value_usd: Optional[float],
    incentive_cost_usd: Optional[float] = 0.0,
) -> Optional[float]:
    """Gross/net outcome value (Conversions * (outcome_value_usd - incentive_cost_usd))."""
    if conversions is None or outcome_value_usd is None:
        return None
    net_unit = float(outcome_value_usd) - float(incentive_cost_usd or 0.0)
    return round(conversions * net_unit, 2)


def compute_roas(revenue_usd: Optional[float], cost_usd: Optional[float]) -> Optional[float]:
    """Return on ad spend (Revenue / Cost), or None if unavailable/zero cost."""
    val = safe_divide(revenue_usd, cost_usd)
    return round(val, 4) if val is not None else None


def compute_net_value(
    conversions: Optional[int],
    cost_usd: Optional[float],
    outcome_value_usd: Optional[float],
    incentive_cost_usd: Optional[float] = 0.0,
) -> Optional[float]:
    """Net contribution in USD: Conversions * (outcome_value_usd - incentive_cost_usd) - Cost."""
    rev = compute_revenue(conversions, outcome_value_usd, incentive_cost_usd)
    if rev is None or cost_usd is None:
        return None
    return round(rev - float(cost_usd), 2)


def compute_secondary_rate_pct(
    numerator: Optional[int],
    denominator: Optional[int],
) -> Optional[float]:
    """Secondary metric percentage (100 * numerator / denominator), or None if missing/zero denominator."""
    val = safe_divide(numerator, denominator)
    return round(val * 100.0, 2) if val is not None else None


def evaluate_secondary_limit(
    value_pct: Optional[float],
    operator: str,
    limit_pct: float,
) -> Optional[bool]:
    """Evaluate secondary limit check, returning None when value_pct is unavailable."""
    if value_pct is None:
        return None
    if operator == "<=":
        return value_pct <= limit_pct + 1e-9
    if operator == ">=":
        return value_pct >= limit_pct - 1e-9
    if operator == "<":
        return value_pct < limit_pct
    if operator == ">":
        return value_pct > limit_pct
    if operator == "==":
        return abs(value_pct - limit_pct) <= 1e-9
    raise ValueError(f"Unsupported secondary operator: {operator}")


def compute_performance_bundle(
    impressions: Optional[int],
    clicks: Optional[int],
    cost_usd: Optional[float],
    conversions: Optional[int],
    outcome_value_usd: Optional[float] = None,
    incentive_cost_usd: Optional[float] = None,
) -> dict[str, Any]:
    """Compute full Phase 5 funnel & financial metric bundle safely."""
    revenue = compute_revenue(conversions, outcome_value_usd, incentive_cost_usd)
    net_val = compute_net_value(conversions, cost_usd, outcome_value_usd, incentive_cost_usd)
    return {
        "impressions": impressions,
        "clicks": clicks,
        "cost_usd": round(float(cost_usd), 4) if cost_usd is not None else None,
        "conversions": conversions,
        "ctr": compute_ctr(clicks, impressions),
        "ctr_pct": compute_ctr_pct(clicks, impressions),
        "cpc_usd": compute_cpc(cost_usd, clicks),
        "conversion_rate": compute_conversion_rate(conversions, clicks),
        "conversion_rate_pct": compute_conversion_rate_pct(conversions, clicks),
        "cpa_usd": compute_cpa(cost_usd, conversions),
        "revenue_usd": revenue,
        "roas": compute_roas(revenue, cost_usd),
        "net_value_usd": net_val,
        "net_value_per_dollar_spend": (
            round(net_val / float(cost_usd), 4)
            if net_val is not None and cost_usd is not None and float(cost_usd) > 0
            else None
        ),
    }


def format_timestamp_ms(ms: int) -> str:
    """Format milliseconds into MM:SS or MM:SS.d (preserving 00:00 cleanly)."""
    if ms < 0:
        raise ValueError(f"Timestamp milliseconds cannot be negative: {ms}")
    minutes = int(ms // 60000)
    seconds = (ms % 60000) / 1000.0
    if abs(seconds - round(seconds)) < 1e-6:
        return f"{minutes:02d}:{int(round(seconds)):02d}"
    sec_str = f"{seconds:04.1f}".rstrip("0").rstrip(".")
    return f"{minutes:02d}:{sec_str}"
