"""Tests for Phase 9: Budget Optimization Engine (all 10 required scenarios + real cases)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from budget_optimizer import optimize_budget_allocation
from data_tools import MarketingDataToolkit


def _cand(
    scope_id: str,
    ad_id: str,
    *,
    eligible: bool = True,
    spend: float = 50.0,
    outcomes: int | None = 10,
    primary_val: float | None = 5.0,
    primary_status: str = "confirmed",
    sec_val: float | None = 4.0,
    sec_status: str = "confirmed",
    meets_limit: bool | None = True,
    eff_cap: float | None = 100.0,
    scope_cap: float | None = 100.0,
    nv_per_dollar: float | None = None,
) -> dict:
    return {
        "scope_id": scope_id,
        "ad_id": ad_id,
        "eligible": eligible,
        "pooled_spend_usd": spend,
        "qualifying_outcomes": outcomes,
        "primary": {"name": "cost_per_outcome", "value": primary_val, "unit": "USD", "status": primary_status},
        "secondary": {"name": "return_rate", "value": sec_val, "unit": "percent", "status": sec_status, "operator": "<=", "limit": 10.0, "meets_limit": meets_limit},
        "effective_max_spend_usd": eff_cap,
        "scope_details": {"scope_max_spend_usd": scope_cap},
        "performance_bundle": {"net_value_per_dollar_spend": nv_per_dollar},
    }


def _assert_invariant(res: dict, budget: float) -> None:
    total = sum(a["allocation_usd"] for a in res["allocations"])
    assert all(a["allocation_usd"] >= 0 for a in res["allocations"])
    assert res["unallocated_budget_usd"] >= 0
    assert abs((total + res["unallocated_budget_usd"]) - budget) < 1e-4


def test_1_single_advertisement() -> None:
    res = optimize_budget_allocation(120.0, "cost_per_outcome", [_cand("s1", "a1", eff_cap=80.0, scope_cap=80.0)])
    _assert_invariant(res, 120.0)
    assert res["allocations"] == [{"ad_variant_id": "a1", "scope": {"scope_id": "s1"}, "allocation_usd": 80.0}]
    assert res["unallocated_budget_usd"] == 40.0


def test_2_multiple_advertisements() -> None:
    cands = [
        _cand("s1", "a1", primary_val=8.0, eff_cap=60.0, scope_cap=100.0),
        _cand("s1", "a2", primary_val=4.0, eff_cap=60.0, scope_cap=100.0),
        _cand("s2", "a3", primary_val=6.0, eff_cap=70.0, scope_cap=70.0),
    ]
    res = optimize_budget_allocation(150.0, "cost_per_outcome", cands)
    _assert_invariant(res, 150.0)
    # Order: s1/a2 ($4, cap $60) -> s2/a3 ($6, cap $70) -> s1/a1 ($8, remaining scope s1 cap is 100-60=40, remaining budget=20)
    assert [(a["scope"]["scope_id"], a["ad_variant_id"], a["allocation_usd"]) for a in res["allocations"]] == [
        ("s1", "a2", 60.0),
        ("s2", "a3", 70.0),
        ("s1", "a1", 20.0),
    ]
    assert res["unallocated_budget_usd"] == 0.0


def test_3_very_small_budget() -> None:
    res = optimize_budget_allocation(0.05, "cost_per_outcome", [_cand("s1", "a1", eff_cap=50.0, scope_cap=50.0)])
    _assert_invariant(res, 0.05)
    assert res["allocations"][0]["allocation_usd"] == 0.05
    assert res["unallocated_budget_usd"] == 0.0


def test_4_large_budget_leaves_excess_unallocated() -> None:
    res = optimize_budget_allocation(10000.0, "cost_per_outcome", [_cand("s1", "a1", eff_cap=75.0, scope_cap=75.0)])
    _assert_invariant(res, 10000.0)
    assert res["total_allocated_usd"] == 75.0
    assert res["unallocated_budget_usd"] == 9925.0


def test_5_zero_budget() -> None:
    res = optimize_budget_allocation(0.0, "cost_per_outcome", [_cand("s1", "a1")])
    _assert_invariant(res, 0.0)
    assert res["allocations"] == []
    assert res["unallocated_budget_usd"] == 0.0


def test_6_restricted_advertisements() -> None:
    cands = [
        _cand("s1", "a_fail_sec", primary_val=2.0, meets_limit=False),
        _cand("s1", "a_zero_cap", primary_val=3.0, eff_cap=0.0),
        _cand("s1", "a_ok", primary_val=7.0, eff_cap=50.0, scope_cap=100.0),
    ]
    res = optimize_budget_allocation(100.0, "cost_per_outcome", cands)
    _assert_invariant(res, 100.0)
    assert [a["ad_variant_id"] for a in res["allocations"]] == ["a_ok"]
    assert res["unallocated_budget_usd"] == 50.0


def test_7_placement_limits_across_ads_in_same_scope() -> None:
    cands = [
        _cand("s1", "a1", primary_val=3.0, eff_cap=60.0, scope_cap=80.0),
        _cand("s1", "a2", primary_val=5.0, eff_cap=60.0, scope_cap=80.0),
    ]
    res = optimize_budget_allocation(200.0, "cost_per_outcome", cands)
    _assert_invariant(res, 200.0)
    assert res["total_allocated_usd"] == 80.0
    assert res["unallocated_budget_usd"] == 120.0


def test_8_no_eligible_advertisements() -> None:
    cands = [_cand("s1", "a1", eligible=False, eff_cap=0.0)]
    res = optimize_budget_allocation(150.0, "cost_per_outcome", cands)
    _assert_invariant(res, 150.0)
    assert res["allocations"] == []
    assert res["unallocated_budget_usd"] == 150.0


def test_9_missing_or_pending_performance_data() -> None:
    cands = [
        _cand("s1", "a_pending_sec", sec_status="pending", meets_limit=None),
        _cand("s1", "a_pending_prim", primary_val=None, primary_status="pending", outcomes=None),
        _cand("s1", "a_zero_outcomes", primary_val=None, primary_status="unavailable", outcomes=0),
    ]
    res = optimize_budget_allocation(100.0, "cost_per_outcome", cands)
    _assert_invariant(res, 100.0)
    assert res["allocations"] == []
    assert res["unallocated_budget_usd"] == 100.0


def test_10_budget_rounding_invariant() -> None:
    cands = [
        _cand("s1", "a1", primary_val=2.0, eff_cap=33.33, scope_cap=100.0),
        _cand("s2", "a2", primary_val=3.0, eff_cap=33.33, scope_cap=100.0),
        _cand("s3", "a3", primary_val=4.0, eff_cap=33.35, scope_cap=100.0),
    ]
    res = optimize_budget_allocation(100.0, "cost_per_outcome", cands)
    _assert_invariant(res, 100.0)
    assert res["total_allocated_usd"] == 100.0
    assert res["unallocated_budget_usd"] == 0.0


def test_net_value_ranking_and_gold_sample_alignment() -> None:
    tk = MarketingDataToolkit(DATASET_DIR)
    with (DATASET_DIR / "sample_marketing_requests.csv").open("r", encoding="utf-8") as f:
        reqs = {r["case_id"]: r for r in csv.DictReader(f)}
    with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8") as f:
        golds = {r["case_id"]: r for r in csv.DictReader(f)}

    # Check representative sample cases across all 3 objectives: case_01, case_03, case_12, case_13, case_27
    for cid in ("case_01", "case_03", "case_12", "case_13", "case_27"):
        r = reqs[cid]
        perf = tk.get_performance_by_scope(
            case_id=cid,
            as_of=r["as_of"],
            objective=r["objective"],
            success_event=r["success_event"],
            secondary_metric=r["secondary_metric"],
            secondary_operator=r["secondary_operator"],
            secondary_limit_pct=float(r["secondary_limit_pct"]),
            outcome_value_usd=float(r["outcome_value_usd"]) if r["outcome_value_usd"] else None,
            incentive_cost_usd=float(r["incentive_cost_usd"]) if r["incentive_cost_usd"] else None,
        )
        res = optimize_budget_allocation(
            budget_usd=float(r["budget_usd"]),
            objective=r["objective"],
            candidates=perf["candidates"],
            scopes_summary=perf["scopes_summary"],
        )
        _assert_invariant(res, float(r["budget_usd"]))
        gold_allocs = {
            (a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"])
            for a in json.loads(golds[cid]["allocations_json"])
        }
        pred_allocs = {
            (a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"])
            for a in res["allocations"]
        }
        assert pred_allocs == gold_allocs, f"{cid}: {pred_allocs} != {gold_allocs}"
        assert abs(res["unallocated_budget_usd"] - float(golds[cid]["unallocated_budget_usd"])) < 1e-4
