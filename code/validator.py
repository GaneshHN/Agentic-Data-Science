"""Independent constraint & CSV schema validation layer (Phases 10 & 11).

This module queries SQLite databases and request CSVs directly and does NOT
depend on the agent or MarketingDataToolkit.
"""

from __future__ import annotations

import csv
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel

from schemas import CampaignPlanOutput


REQUIRED_OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _eval_op(value: float, op: str, limit: float) -> bool:
    if op == "<=":
        return value <= limit + 1e-9
    if op == ">=":
        return value >= limit - 1e-9
    if op == "<":
        return value < limit
    if op == ">":
        return value > limit
    if op == "==":
        return abs(value - limit) <= 1e-9
    return False


def _is_finite_number(val: Any) -> bool:
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


class IndependentPlanValidator:
    """Independently validates output rows and CSV files against SQLite source truth."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir
        self._source_dates = self._load_source_dates()

    def _conn(self, db_name: str) -> closing[sqlite3.Connection]:
        db_path = self.dataset_dir / db_name
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return closing(conn)

    def _load_source_dates(self) -> dict[str, Optional[str]]:
        dates: dict[str, Optional[str]] = {}
        specs = [
            ("case_scopes.sqlite", "SELECT scope_id, NULL AS dt FROM case_scopes"),
            ("ads.sqlite", "SELECT ad_id, NULL AS dt FROM ads"),
            ("delivery_report.sqlite", "SELECT delivery_id, delivery_date AS dt FROM delivery_report"),
            ("outcome_reports.sqlite", "SELECT report_id, reported_on AS dt FROM outcome_reports"),
            ("secondary_reports.sqlite", "SELECT report_id, reported_on AS dt FROM secondary_reports"),
            ("ad_limits.sqlite", "SELECT limit_id, reported_on AS dt FROM ad_limits"),
            ("ab_tests.sqlite", "SELECT DISTINCT comparison_id, reported_on AS dt FROM ab_tests"),
            ("video_segment_metrics.sqlite", "SELECT segment_report_id, reported_on AS dt FROM video_segment_metrics"),
        ]
        for db_name, sql in specs:
            with self._conn(db_name) as c:
                for sid, dt in c.execute(sql).fetchall():
                    dates[str(sid)] = str(dt) if dt is not None else None
        return dates

    def _fetch_independent_ground_truth(self, req: dict[str, str]) -> dict[str, Any]:
        case_id = req["case_id"]
        campaign_id = req["campaign_id"]
        as_of = req["as_of"]

        with self._conn("case_scopes.sqlite") as c:
            scopes = {r["scope_id"]: dict(r) for r in c.execute("SELECT * FROM case_scopes WHERE case_id = ?", (case_id,)).fetchall()}

        with self._conn("ads.sqlite") as c:
            ads = {r["ad_id"]: dict(r) for r in c.execute("SELECT * FROM ads WHERE campaign_id = ?", (campaign_id,)).fetchall()}

        scope_ids = list(scopes.keys())
        deliveries: list[dict[str, Any]] = []
        if scope_ids:
            ph = ",".join("?" for _ in scope_ids)
            with self._conn("delivery_report.sqlite") as c:
                deliveries = [
                    dict(r)
                    for r in c.execute(
                        f"SELECT * FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date <= ?",
                        [*scope_ids, as_of],
                    ).fetchall()
                ]

        del_ids = [d["delivery_id"] for d in deliveries]
        outcomes_by_del: dict[str, dict[str, dict[str, Any]]] = {}
        secondaries_by_del: dict[str, dict[str, dict[str, Any]]] = {}
        if del_ids:
            dph = ",".join("?" for _ in del_ids)
            with self._conn("outcome_reports.sqlite") as c:
                for r in c.execute(
                    f"SELECT * FROM outcome_reports WHERE delivery_id IN ({dph}) AND reported_on <= ? ORDER BY reported_on DESC, report_id DESC",
                    [*del_ids, as_of],
                ).fetchall():
                    outcomes_by_del.setdefault(r["delivery_id"], {}).setdefault(r["event"], dict(r))
            with self._conn("secondary_reports.sqlite") as c:
                for r in c.execute(
                    f"SELECT * FROM secondary_reports WHERE delivery_id IN ({dph}) AND reported_on <= ? ORDER BY reported_on DESC, report_id DESC",
                    [*del_ids, as_of],
                ).fetchall():
                    secondaries_by_del.setdefault(r["delivery_id"], {}).setdefault(r["metric"], dict(r))

        active_limits: dict[tuple[str, str], dict[str, Any]] = {}
        if scope_ids:
            ph = ",".join("?" for _ in scope_ids)
            with self._conn("ad_limits.sqlite") as c:
                for r in c.execute(
                    f"SELECT * FROM ad_limits WHERE scope_id IN ({ph}) AND reported_on <= ? AND effective_on <= ? ORDER BY effective_on DESC, reported_on DESC, limit_id DESC",
                    [*scope_ids, as_of, as_of],
                ).fetchall():
                    active_limits.setdefault((r["scope_id"], r["ad_id"]), dict(r))

        valid_ab_ids: set[str] = set()
        cam_ad_ids = list(ads.keys())
        all_del_candidates = set(del_ids)
        if cam_ad_ids:
            aph = ",".join("?" for _ in cam_ad_ids)
            with self._conn("delivery_report.sqlite") as c:
                for r in c.execute(f"SELECT delivery_id FROM delivery_report WHERE ad_id IN ({aph}) AND delivery_date <= ?", [*cam_ad_ids, as_of]).fetchall():
                    all_del_candidates.add(r["delivery_id"])
        if all_del_candidates:
            ab_ph = ",".join("?" for _ in all_del_candidates)
            with self._conn("ab_tests.sqlite") as c:
                for r in c.execute(
                    f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({ab_ph}) AND reported_on <= ?",
                    [*sorted(all_del_candidates), as_of],
                ).fetchall():
                    valid_ab_ids.add(r["comparison_id"])

        # Pool deliveries per (scope_id, ad_id)
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for d in deliveries:
            grouped.setdefault((d["scope_id"], d["ad_id"]), []).append(d)

        perf_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
        success_event = req["success_event"]
        objective = req["objective"]
        sec_metric = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_limit = float(req["secondary_limit_pct"])
        out_val = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else 0.0
        inc_cost = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else 0.0

        for (sid, aid), dlist in grouped.items():
            spend = sum(float(d["spend_usd"]) for d in dlist)
            o_rows = [outcomes_by_del.get(d["delivery_id"], {}).get(success_event) for d in dlist]
            if len(o_rows) == len(dlist) and all(o is not None for o in o_rows):
                if any(o["count"] is None for o in o_rows):
                    p_status, outcomes = "pending", None
                else:
                    p_status, outcomes = "confirmed", sum(int(o["count"]) for o in o_rows)
            else:
                p_status, outcomes = "unavailable", None

            p_val: Optional[float] = None
            if p_status == "confirmed" and outcomes is not None:
                if objective == "cost_per_outcome":
                    p_val = round(spend / outcomes, 2) if outcomes > 0 else None
                    if p_val is None:
                        p_status = "unavailable"
                elif objective == "max_confirmed_outcomes":
                    p_val = float(outcomes)
                elif objective == "net_value":
                    p_val = round(outcomes * (out_val - inc_cost) - spend, 2)

            s_rows = [secondaries_by_del.get(d["delivery_id"], {}).get(sec_metric) for d in dlist]
            s_val: Optional[float] = None
            meets: Optional[bool] = None
            if len(s_rows) == len(dlist) and all(s is not None for s in s_rows):
                if any(s["numerator"] is None for s in s_rows):
                    s_status = "pending"
                else:
                    num = sum(int(s["numerator"]) for s in s_rows)
                    den = sum(int(s["denominator"]) for s in s_rows)
                    if den > 0:
                        s_status = "confirmed"
                        s_val = round(100.0 * num / den, 2)
                        meets = _eval_op(s_val, sec_op, sec_limit)
                    else:
                        s_status = "unavailable"
            else:
                s_status = "unavailable"

            perf_by_pair[(sid, aid)] = {
                "spend": spend,
                "outcomes": outcomes,
                "primary_status": p_status,
                "primary_value": p_val,
                "secondary_status": s_status,
                "secondary_value": s_val,
                "meets_limit": meets,
            }

        return {
            "scopes": scopes,
            "ads": ads,
            "active_limits": active_limits,
            "valid_ab_ids": valid_ab_ids,
            "perf_by_pair": perf_by_pair,
        }

    def validate_row(self, req: dict[str, str], row: dict[str, str]) -> dict[str, Any]:
        """Independently audit one output CSV row against SQLite ground truth."""
        case_id = req["case_id"]
        as_of = req["as_of"]
        budget_usd = float(req["budget_usd"])

        evidence_errors: list[str] = []
        evidence_warnings: list[str] = []
        comparison_errors: list[str] = []
        comparison_warnings: list[str] = []
        decision_errors: list[str] = []
        decision_warnings: list[str] = []

        # 1. Row case_id & schema check
        if row.get("case_id") != case_id:
            decision_errors.append(f"Row case_id '{row.get('case_id')}' does not match request '{case_id}'.")

        json_cols = [
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ]
        parsed_arrays: dict[str, Any] = {}
        for col in json_cols:
            try:
                val = json.loads(row[col])
                if not isinstance(val, list):
                    decision_errors.append(f"Column {col} must be a JSON array, got {type(val).__name__}.")
                else:
                    parsed_arrays[col] = val
            except Exception as exc:
                decision_errors.append(f"Invalid JSON in {col}: {exc}")

        if not _is_finite_number(row.get("unallocated_budget_usd")):
            decision_errors.append(f"Invalid numeric unallocated_budget_usd: {row.get('unallocated_budget_usd')}")

        if decision_errors:
            return {
                "case_id": case_id,
                "valid": False,
                "evidence_verdict": "FAIL",
                "comparison_verdict": "FAIL",
                "decision_verdict": "FAIL",
                "evidence_errors": evidence_errors,
                "evidence_warnings": evidence_warnings,
                "comparison_errors": comparison_errors,
                "comparison_warnings": comparison_warnings,
                "decision_errors": decision_errors,
                "decision_warnings": decision_warnings,
            }

        try:
            plan = CampaignPlanOutput(
                allocations_json=parsed_arrays["allocations_json"],
                unallocated_budget_usd=float(row["unallocated_budget_usd"]),
                decision_metrics_json=parsed_arrays["decision_metrics_json"],
                creative_recommendations_json=parsed_arrays["creative_recommendations_json"],
                comparisons_json=parsed_arrays["comparisons_json"],
                evidence_refs_json=parsed_arrays["evidence_refs_json"],
                rationale=row.get("rationale", ""),
            )
        except Exception as exc:
            decision_errors.append(f"Pydantic schema validation failed: {exc}")
            return {
                "case_id": case_id,
                "valid": False,
                "evidence_verdict": "FAIL",
                "comparison_verdict": "FAIL",
                "decision_verdict": "FAIL",
                "evidence_errors": evidence_errors,
                "evidence_warnings": evidence_warnings,
                "comparison_errors": comparison_errors,
                "comparison_warnings": comparison_warnings,
                "decision_errors": decision_errors,
                "decision_warnings": decision_warnings,
            }

        gt = self._fetch_independent_ground_truth(req)

        # 2. Evidence validity & cutoff check
        if not plan.evidence_refs_json:
            evidence_warnings.append("evidence_refs_json is empty.")
        for ref in plan.evidence_refs_json:
            sid = ref.source_id
            if sid in (case_id, req["campaign_id"]):
                continue
            if sid not in self._source_dates:
                evidence_warnings.append(f"Unknown source_id '{sid}' in evidence_refs_json.")
            else:
                dt = self._source_dates[sid]
                if dt is not None and dt > as_of:
                    evidence_errors.append(f"Temporal cutoff violation: '{sid}' date {dt} > as_of {as_of}.")

        # 3. Budget, eligibility, placement & ad_limit checks
        if plan.unallocated_budget_usd < -1e-6 or not _is_finite_number(plan.unallocated_budget_usd):
            decision_errors.append(f"Invalid unallocated_budget_usd: {plan.unallocated_budget_usd}")

        scope_spend: dict[str, float] = {}
        total_alloc = 0.0
        for idx, alloc in enumerate(plan.allocations_json):
            amt = alloc.allocation_usd
            sid = alloc.scope.scope_id
            aid = alloc.ad_variant_id
            if not _is_finite_number(amt) or amt <= 0:
                decision_errors.append(f"Allocation[{idx}] has non-positive/invalid amount {amt}.")
                continue
            total_alloc += amt

            scope = gt["scopes"].get(sid)
            if scope is None:
                decision_errors.append(f"Allocation[{idx}] references scope '{sid}' not belonging to '{case_id}'.")
                continue
            if scope.get("eligible") != 1:
                decision_errors.append(f"Allocation[{idx}] funds ineligible scope '{sid}'.")
                continue

            ad = gt["ads"].get(aid)
            if ad is None:
                decision_errors.append(f"Allocation[{idx}] references ad '{aid}' not in campaign '{req['campaign_id']}'.")
            elif ad.get("ad_source") == "peer":
                decision_errors.append(f"Allocation[{idx}] attempts to fund peer ad '{aid}'.")

            scope_spend[sid] = scope_spend.get(sid, 0.0) + amt
            s_cap = scope.get("max_spend_usd")
            if s_cap is not None and scope_spend[sid] > float(s_cap) + 1e-6:
                decision_errors.append(f"Scope '{sid}' total spend ${scope_spend[sid]} exceeds cap ${s_cap}.")

            lim = gt["active_limits"].get((sid, aid))
            if lim is not None:
                if lim.get("remaining_capacity") == 0:
                    decision_errors.append(f"Allocation[{idx}] funds ({aid}, {sid}) with 0 remaining_capacity.")
                if lim.get("max_spend_usd") is not None and amt > float(lim["max_spend_usd"]) + 1e-6:
                    decision_errors.append(f"Allocation[{idx}] (${amt}) exceeds ad_limit (${lim['max_spend_usd']}).")

            perf = gt["perf_by_pair"].get((sid, aid))
            if perf is None:
                decision_warnings.append(f"Allocation[{idx}] ({aid}, {sid}) has no historical deliveries by {as_of}.")
            else:
                if perf["primary_status"] != "confirmed":
                    decision_errors.append(f"Allocation[{idx}] ({aid}, {sid}) funded with unconfirmed primary status '{perf['primary_status']}'.")
                if perf["secondary_status"] != "confirmed":
                    decision_errors.append(f"Allocation[{idx}] ({aid}, {sid}) funded with unconfirmed secondary status '{perf['secondary_status']}'.")
                elif perf["meets_limit"] is False:
                    decision_errors.append(f"Allocation[{idx}] ({aid}, {sid}) violates secondary metric limit.")

        if abs((total_alloc + plan.unallocated_budget_usd) - budget_usd) > 1e-3:
            decision_errors.append(
                f"Budget mismatch: allocated ({total_alloc}) + unallocated ({plan.unallocated_budget_usd}) != budget ({budget_usd})."
            )

        # 4. Decision metrics math verification
        for dm in plan.decision_metrics_json:
            perf = gt["perf_by_pair"].get((dm.scope.scope_id, dm.ad_variant_id))
            if perf is None:
                continue
            if dm.primary.status != perf["primary_status"]:
                comparison_warnings.append(
                    f"Primary status mismatch for ({dm.ad_variant_id}, {dm.scope.scope_id}): "
                    f"{dm.primary.status} vs {perf['primary_status']}."
                )
            elif perf["primary_value"] is not None and dm.primary.value is not None:
                if abs(float(dm.primary.value) - float(perf["primary_value"])) > 0.15:
                    comparison_errors.append(
                        f"Primary metric mismatch for ({dm.ad_variant_id}, {dm.scope.scope_id}): "
                        f"{dm.primary.value} vs {perf['primary_value']}."
                    )
            if dm.secondary.status != perf["secondary_status"]:
                comparison_warnings.append(
                    f"Secondary status mismatch for ({dm.ad_variant_id}, {dm.scope.scope_id}): "
                    f"{dm.secondary.status} vs {perf['secondary_status']}."
                )
            elif perf["secondary_value"] is not None and dm.secondary.value is not None:
                if abs(float(dm.secondary.value) - float(perf["secondary_value"])) > 0.15:
                    comparison_errors.append(
                        f"Secondary metric mismatch for ({dm.ad_variant_id}, {dm.scope.scope_id}): "
                        f"{dm.secondary.value}% vs {perf['secondary_value']}%."
                    )
                if dm.secondary.meets_limit != perf["meets_limit"]:
                    comparison_errors.append(
                        f"Secondary meets_limit mismatch for ({dm.ad_variant_id}, {dm.scope.scope_id})."
                    )

        # 5. Comparison validity checks
        for comp in plan.comparisons_json:
            if comp.status == "analyzed":
                if not comp.comparison_id or comp.comparison_id not in gt["valid_ab_ids"]:
                    comparison_errors.append(
                        f"Analyzed comparison '{comp.comparison_id}' not valid/reported by {as_of}."
                    )
            elif comp.status == "proposed":
                if comp.estimated_cost_usd is not None and comp.available_for_test_usd is not None and comp.fits_budget is not None:
                    expected_fits = comp.estimated_cost_usd <= comp.available_for_test_usd + 1e-6
                    if comp.fits_budget != expected_fits:
                        comparison_errors.append(
                            f"Proposed test fits_budget={comp.fits_budget} contradicts "
                            f"estimated_cost={comp.estimated_cost_usd} vs available={comp.available_for_test_usd}."
                        )

        ev_v = "FAIL" if evidence_errors else ("WARN" if evidence_warnings else "PASS")
        cp_v = "FAIL" if comparison_errors else ("WARN" if comparison_warnings else "PASS")
        dc_v = "FAIL" if decision_errors else ("WARN" if decision_warnings else "PASS")
        valid = not (evidence_errors or comparison_errors or decision_errors)

        return {
            "case_id": case_id,
            "valid": valid,
            "evidence_verdict": ev_v,
            "comparison_verdict": cp_v,
            "decision_verdict": dc_v,
            "evidence_errors": evidence_errors,
            "evidence_warnings": evidence_warnings,
            "comparison_errors": comparison_errors,
            "comparison_warnings": comparison_warnings,
            "decision_errors": decision_errors,
            "decision_warnings": decision_warnings,
            "perf_summary": gt["perf_by_pair"],
        }


def validate_output_csv(
    input_csv: Path,
    output_csv: Path,
    dataset_dir: Path,
) -> dict[str, Any]:
    """Independently validate an entire generated output.csv file against input_csv and SQLite."""
    if not output_csv.exists():
        return {"valid": False, "errors": [f"Output CSV not found: {output_csv}"], "row_results": []}

    raw_bytes = output_csv.read_bytes()
    if b"\r\n" in raw_bytes:
        eol_ok = False
    else:
        eol_ok = True

    with input_csv.open("r", encoding="utf-8", newline="") as fh:
        requests = list(csv.DictReader(fh))
    req_by_id = {r["case_id"]: r for r in requests}

    errors: list[str] = []
    if not eol_ok:
        errors.append("Output CSV contains CRLF line endings; expected LF only.")

    with output_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != REQUIRED_OUTPUT_COLUMNS:
            errors.append(f"Header mismatch: got {reader.fieldnames}, expected {REQUIRED_OUTPUT_COLUMNS}.")
            return {"valid": False, "errors": errors, "row_results": []}
        out_rows = list(reader)

    if len(out_rows) != len(requests):
        errors.append(f"Row count mismatch: got {len(out_rows)}, expected {len(requests)}.")

    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    extra_ids: list[str] = []
    for r in out_rows:
        cid = r["case_id"]
        if cid in seen_ids:
            dup_ids.append(cid)
        seen_ids.add(cid)
        if cid not in req_by_id:
            extra_ids.append(cid)

    missing_ids = [r["case_id"] for r in requests if r["case_id"] not in seen_ids]
    if dup_ids:
        errors.append(f"Duplicate case_ids: {dup_ids}")
    if missing_ids:
        errors.append(f"Missing case_ids ({len(missing_ids)}): {missing_ids[:10]}")
    if extra_ids:
        errors.append(f"Unexpected case_ids: {extra_ids[:10]}")

    validator = IndependentPlanValidator(dataset_dir)
    row_results: list[dict[str, Any]] = []
    invalid_rows = 0
    for r in out_rows:
        cid = r["case_id"]
        if cid in req_by_id:
            res = validator.validate_row(req_by_id[cid], r)
            row_results.append(res)
            if not res["valid"]:
                invalid_rows += 1

    if invalid_rows > 0:
        errors.append(f"{invalid_rows} row(s) failed independent constraint/evidence/schema validation.")

    return {
        "valid": len(errors) == 0,
        "total_expected": len(requests),
        "total_rows": len(out_rows),
        "invalid_rows": invalid_rows,
        "errors": errors,
        "row_results": row_results,
    }
