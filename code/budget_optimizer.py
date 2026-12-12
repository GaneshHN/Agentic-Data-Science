"""Deterministic constrained budget optimization engine (Phase 9)."""

from __future__ import annotations

from typing import Any, Optional


def _round_usd(value: float) -> float:
    return round(float(value) + 1e-12, 2)


def _score_candidate(candidate: dict[str, Any], objective: str) -> Optional[tuple[float, ...]]:
    """
    Compute deterministic priority key (higher is better) for an eligible, confirmed,
    limit-compliant candidate. Returns None if candidate cannot be funded.
    """
    if not candidate.get("eligible"):
        return None

    primary = candidate.get("primary") or {}
    secondary = candidate.get("secondary") or {}

    if primary.get("status") != "confirmed" or primary.get("value") is None:
        return None
    if secondary.get("status") != "confirmed" or secondary.get("meets_limit") is not True:
        return None

    outcomes = candidate.get("qualifying_outcomes")
    spend = float(candidate.get("pooled_spend_usd") or 0.0)
    if outcomes is None or outcomes <= 0 or spend <= 0:
        return None

    eff_cap = candidate.get("effective_max_spend_usd")
    if eff_cap is not None and float(eff_cap) <= 0:
        return None

    val = float(primary["value"])
    if objective == "cost_per_outcome":
        if val <= 0:
            return None
        # Lower cost per outcome is better -> maximize -cost_per_outcome
        return (-val, float(outcomes), -spend)
    if objective == "max_confirmed_outcomes":
        # Maximize outcomes per dollar of spend (equivalent to fractional knapsack efficiency)
        outcomes_per_dollar = float(outcomes) / spend
        return (outcomes_per_dollar, float(outcomes), -spend)
    if objective == "net_value":
        bundle = candidate.get("performance_bundle") or {}
        nv_per_dollar = bundle.get("net_value_per_dollar_spend")
        if nv_per_dollar is None:
            nv_per_dollar = val / spend
        # Never fund negative or zero net-value options
        if float(nv_per_dollar) <= 0:
            return None
        return (float(nv_per_dollar), val, float(outcomes))

    raise ValueError(f"Unsupported objective: {objective}")


def optimize_budget_allocation(
    budget_usd: float,
    objective: str,
    candidates: list[dict[str, Any]],
    scopes_summary: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """
    Solve the bounded fractional knapsack budget allocation problem:
      Maximize objective value subject to:
        - allocation_usd >= 0 for all (ad_id, scope_id)
        - allocation_usd <= effective_max_spend_usd per (ad_id, scope_id)
        - sum_{ad in scope} allocation_usd <= scope.max_spend_usd
        - sum_{all} allocation_usd <= budget_usd
        - only eligible scopes, confirmed metrics, and secondary limit compliant variants
      Invariant: sum(allocations) + unallocated_budget_usd == budget_usd
    """
    available = _round_usd(max(0.0, float(budget_usd)))
    if available <= 0 or not candidates:
        return {
            "allocations": [],
            "total_allocated_usd": 0.0,
            "unallocated_budget_usd": available,
            "objective": objective,
            "notes": ["Zero available budget or no historical candidates; leaving budget unallocated."],
        }

    scope_remaining: dict[str, Optional[float]] = {}
    if scopes_summary:
        for s in scopes_summary:
            cap = s.get("max_spend_usd")
            scope_remaining[s["scope_id"]] = _round_usd(float(cap)) if cap is not None else None
    else:
        for c in candidates:
            sid = c["scope_id"]
            if sid not in scope_remaining:
                cap = (c.get("scope_details") or {}).get("scope_max_spend_usd")
                scope_remaining[sid] = _round_usd(float(cap)) if cap is not None else None

    scored: list[tuple[tuple[float, ...], str, str, dict[str, Any]]] = []
    skipped: list[dict[str, str]] = []
    for cand in candidates:
        key = _score_candidate(cand, objective)
        if key is None:
            skipped.append({
                "scope_id": cand["scope_id"],
                "ad_id": cand["ad_id"],
                "reason": "Ineligible, unconfirmed/pending metric, failed secondary limit, zero outcomes, or zero cap.",
            })
            continue
        scored.append((key, cand["scope_id"], cand["ad_id"], cand))

    # Deterministic descending sort by priority score, tie-breaking by scope_id, ad_id ascending
    scored.sort(key=lambda item: (tuple(-x for x in item[0]), item[1], item[2]))

    remaining_budget = available
    allocations: list[dict[str, Any]] = []

    for key, scope_id, ad_id, cand in scored:
        if remaining_budget <= 1e-6:
            break
        s_cap = scope_remaining.get(scope_id)
        ad_eff_cap = cand.get("effective_max_spend_usd")

        caps = [remaining_budget]
        if s_cap is not None:
            caps.append(max(0.0, float(s_cap)))
        if ad_eff_cap is not None:
            caps.append(max(0.0, float(ad_eff_cap)))

        alloc_amt = _round_usd(min(caps))
        if alloc_amt <= 0:
            continue

        # Clean integer formatting when exact whole dollar, else 2-decimal float
        alloc_clean: float = float(int(round(alloc_amt))) if abs(alloc_amt - round(alloc_amt)) < 1e-6 else alloc_amt
        allocations.append({
            "ad_variant_id": ad_id,
            "scope": {"scope_id": scope_id},
            "allocation_usd": alloc_clean,
        })
        remaining_budget = _round_usd(remaining_budget - alloc_clean)
        if s_cap is not None:
            scope_remaining[scope_id] = _round_usd(s_cap - alloc_clean)

    total_allocated = _round_usd(sum(float(a["allocation_usd"]) for a in allocations))
    unallocated = _round_usd(available - total_allocated)
    unallocated_clean: float = (
        float(int(round(unallocated))) if abs(unallocated - round(unallocated)) < 1e-6 else unallocated
    )

    return {
        "allocations": allocations,
        "total_allocated_usd": total_allocated,
        "unallocated_budget_usd": unallocated_clean,
        "objective": objective,
        "skipped_candidates": skipped,
        "notes": [
            f"Allocated ${total_allocated:.2f} across {len(allocations)} placement(s); "
            f"${unallocated_clean:.2f} unallocated."
        ],
    }
