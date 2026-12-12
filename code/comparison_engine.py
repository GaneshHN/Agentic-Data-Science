"""Deterministic campaign & A/B comparison engine (Phase 7)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Optional


def check_scope_comparability(scope_a: dict[str, Any], scope_b: dict[str, Any]) -> dict[str, Any]:
    """Compare two delivery scopes across audience, geography, platform/channel, device/OS, and language."""
    same_fields = []
    differing_fields = []
    for field in ("country", "region", "audience", "platform", "channel", "device", "os", "language", "age_band"):
        va = scope_a.get(field)
        vb = scope_b.get(field)
        if va == vb:
            same_fields.append(field)
        else:
            differing_fields.append({"field": field, "left": va, "right": vb})
    return {
        "audience_compatible": scope_a.get("audience") == scope_b.get("audience"),
        "language_compatible": scope_a.get("language") == scope_b.get("language"),
        "placement_compatible": (
            scope_a.get("platform") == scope_b.get("platform")
            and scope_a.get("channel") == scope_b.get("channel")
        ),
        "same_dimensions": same_fields,
        "differing_dimensions": differing_fields,
    }


def analyze_ab_comparison(
    comparison_record: dict[str, Any],
    objective: str,
) -> dict[str, Any]:
    """
    Evaluate an A/B comparison record for validity, sufficiency, confounding, and winner determination.
    Follows Phase 7 rules: never claim a winner when an arm is pending/unconfirmed or confounded.
    """
    arms = comparison_record.get("arms", [])
    if len(arms) < 2:
        return {
            "comparison_id": comparison_record.get("comparison_id"),
            "sufficient_evidence": False,
            "winner_arm_id": None,
            "reason": "Fewer than two arms available by as_of.",
        }

    # Check settlement & parity
    spends = [a.get("pooled_spend_usd") for a in arms]
    spend_parity = len({round(float(s or 0.0), 2) for s in spends}) == 1

    all_outcomes_confirmed = all(a.get("pooled_success_event_count") is not None for a in arms)
    all_sec_confirmed = all(a.get("pooled_secondary_pct") is not None for a in arms)

    # Check if secondary windows match across arms
    sec_windows = set()
    for a in arms:
        for sr in a.get("secondary_reports", []):
            sec_windows.add(sr.get("window_days"))
    window_comparable = len(sec_windows) <= 1

    # Detect potential confounding from changed_element descriptions
    changed_texts = " ".join((a.get("changed_element") or "") for a in arms).lower()
    held_texts = " ".join((a.get("held_fixed") or "") for a in arms).lower()
    potentially_confounded = (
        not spend_parity
        or not window_comparable
        or ("both" in changed_texts and "changed" in changed_texts)
    )

    if not all_outcomes_confirmed:
        return {
            "comparison_id": comparison_record.get("comparison_id"),
            "sufficient_evidence": False,
            "spend_parity": spend_parity,
            "window_comparable": window_comparable,
            "potentially_confounded": potentially_confounded,
            "winner_arm_id": None,
            "reason": "One or more arms have pending or unavailable qualifying outcome counts at as_of.",
        }

    # Identify passing arms (meeting secondary limit when known)
    passing_arms = [
        a for a in arms
        if a.get("pooled_secondary_meets_limit") is True
    ]
    pending_sec = [a["arm_id"] for a in arms if a.get("pooled_secondary_meets_limit") is None]

    if pending_sec:
        return {
            "comparison_id": comparison_record.get("comparison_id"),
            "sufficient_evidence": False,
            "spend_parity": spend_parity,
            "window_comparable": window_comparable,
            "potentially_confounded": potentially_confounded,
            "winner_arm_id": None,
            "reason": f"Secondary metric still pending/unavailable for arm(s): {pending_sec}.",
        }

    winner_arm_id: Optional[str] = None
    if passing_arms:
        if objective == "cost_per_outcome":
            valid = [a for a in passing_arms if a.get("pooled_cost_per_outcome") is not None]
            if valid:
                winner_arm_id = min(valid, key=lambda a: a["pooled_cost_per_outcome"])["arm_id"]
        elif objective == "max_confirmed_outcomes":
            winner_arm_id = max(passing_arms, key=lambda a: a["pooled_success_event_count"])["arm_id"]
        else:
            # net_value or other: higher outcomes at equal spend, or lower cost per outcome
            valid = [a for a in passing_arms if a.get("pooled_cost_per_outcome") is not None]
            if valid:
                winner_arm_id = min(valid, key=lambda a: a["pooled_cost_per_outcome"])["arm_id"]

    return {
        "comparison_id": comparison_record.get("comparison_id"),
        "sufficient_evidence": all_outcomes_confirmed and all_sec_confirmed,
        "spend_parity": spend_parity,
        "window_comparable": window_comparable,
        "potentially_confounded": potentially_confounded,
        "passing_arm_ids": [a["arm_id"] for a in passing_arms],
        "winner_arm_id": winner_arm_id,
        "changed_summary": [a.get("changed_element") for a in arms],
        "held_fixed_summary": [a.get("held_fixed") for a in arms],
        "reason": (
            f"Arm {winner_arm_id} leads among arms passing the secondary limit."
            if winner_arm_id
            else "No arm passed the secondary metric limit."
        ),
    }


def evaluate_proposed_test_feasibility(
    arm_cost_usd: float,
    num_arms: int = 2,
    one_time_fee_usd: float = 0.0,
    available_for_test_usd: float = 0.0,
    as_of: Optional[str] = None,
    test_needed_by: Optional[str] = None,
    delivery_days: int = 0,
    reporting_wait_days: int = 0,
) -> dict[str, Any]:
    """Deterministically evaluate proposed A/B test cost and timeline feasibility."""
    estimated_cost = round(float(arm_cost_usd) * int(num_arms) + float(one_time_fee_usd), 2)
    fits_budget = estimated_cost <= float(available_for_test_usd) + 1e-6

    fits_deadline: Optional[bool] = None
    earliest_settle_date: Optional[str] = None
    if as_of and test_needed_by:
        total_days = int(delivery_days) + int(reporting_wait_days)
        settle_dt = date.fromisoformat(as_of) + timedelta(days=total_days)
        earliest_settle_date = settle_dt.isoformat()
        fits_deadline = settle_dt <= date.fromisoformat(test_needed_by)

    return {
        "estimated_cost_usd": estimated_cost,
        "available_for_test_usd": round(float(available_for_test_usd), 2),
        "fits_budget": fits_budget,
        "earliest_settle_date": earliest_settle_date,
        "fits_deadline": fits_deadline,
    }


def compare_candidate_alternatives(
    candidates: list[dict[str, Any]],
    objective: str,
) -> dict[str, Any]:
    """
    Compare eligible candidates within each scope and across scopes, noting comparability
    (audience, placement, measurement window, spend parity) and ranking valid winners.
    """
    by_scope: dict[str, list[dict[str, Any]]] = {}
    for c in candidates:
        by_scope.setdefault(c["scope_id"], []).append(c)

    scope_comparisons: list[dict[str, Any]] = []
    for scope_id, items in sorted(by_scope.items()):
        eligible = bool(items[0]["eligible"])
        confirmed_passing = [
            c for c in items
            if c["eligible"]
            and c["primary"]["status"] == "confirmed"
            and c["primary"]["value"] is not None
            and c["secondary"]["status"] == "confirmed"
            and c["secondary"]["meets_limit"] is True
            and (c["effective_max_spend_usd"] is None or c["effective_max_spend_usd"] > 0)
        ]

        if objective == "cost_per_outcome":
            confirmed_passing.sort(key=lambda c: c["primary"]["value"])
        elif objective == "max_confirmed_outcomes":
            confirmed_passing.sort(key=lambda c: -c["primary"]["value"])
        elif objective == "net_value":
            confirmed_passing.sort(
                key=lambda c: -(c.get("performance_bundle", {}).get("net_value_per_dollar_spend") or -1e9)
            )

        scope_comparisons.append({
            "scope_id": scope_id,
            "eligible": eligible,
            "num_candidates": len(items),
            "ranked_valid_ad_ids": [c["ad_id"] for c in confirmed_passing],
            "failed_secondary_ad_ids": [
                c["ad_id"] for c in items if c["secondary"]["meets_limit"] is False
            ],
            "pending_or_unavailable_ad_ids": [
                c["ad_id"]
                for c in items
                if c["primary"]["status"] != "confirmed" or c["secondary"]["status"] != "confirmed"
            ],
        })

    return {
        "objective": objective,
        "scope_comparisons": scope_comparisons,
    }
