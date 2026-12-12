"""Read-only SQLite/brief query tools, performance engine, and constraint verifier."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Optional

from comparison_engine import (
    analyze_ab_comparison,
    compare_candidate_alternatives,
    evaluate_proposed_test_feasibility,
)
from budget_optimizer import optimize_budget_allocation
from metrics import (
    compute_cpa,
    compute_net_value,
    compute_performance_bundle,
    compute_secondary_rate_pct,
    evaluate_secondary_limit,
    format_timestamp_ms,
)
from request_parser import parse_campaign_brief
from vlm_inspector import VLMCreativeInspector


EXPECTED_TABLES: dict[str, list[str]] = {
    "ads.sqlite": ["ad_id", "campaign_id", "ad_copy", "cta", "media_path", "ad_source", "brand"],
    "case_scopes.sqlite": ["scope_id", "case_id", "country", "region", "audience", "platform", "channel", "eligible", "max_spend_usd"],
    "ad_limits.sqlite": ["limit_id", "scope_id", "ad_id", "max_spend_usd", "remaining_capacity", "effective_on", "reported_on", "reason"],
    "delivery_report.sqlite": ["delivery_id", "scope_id", "delivery_date", "impressions", "clicks", "spend_usd", "ad_id"],
    "outcome_reports.sqlite": ["report_id", "delivery_id", "event", "stage", "count", "reported_on", "settles_on"],
    "secondary_reports.sqlite": ["report_id", "delivery_id", "metric", "numerator", "denominator", "window_days", "reported_on", "settles_on"],
    "ab_tests.sqlite": ["comparison_id", "arm_id", "delivery_id", "assignment_method", "changed_element", "held_fixed", "reported_on"],
    "video_segment_metrics.sqlite": ["segment_report_id", "delivery_id", "segment_start_ms", "segment_end_ms", "playbacks_at_start", "playbacks_at_end", "cta_clicks", "reported_on"],
}


class MarketingDataToolkit:
    """Provides as_of-aware SQLite queries, brief lookup, metrics, comparisons, VLM, and constraint checks."""

    def __init__(self, dataset_dir: Path, vlm_inspector: Optional[VLMCreativeInspector] = None) -> None:
        self.dataset_dir = dataset_dir
        self.vlm_inspector = vlm_inspector
        self._brief_index = self._index_campaign_briefs()

    def _connect(self, db_name: str) -> closing[sqlite3.Connection]:
        db_path = self.dataset_dir / db_name
        if not db_path.exists():
            raise FileNotFoundError(f"Database not found: {db_path}")
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return closing(conn)

    def validate_data_sources(self) -> dict[str, Any]:
        """Verify all expected SQLite databases, tables, columns, and campaign briefs exist."""
        issues: list[str] = []
        table_counts: dict[str, int] = {}
        for db_name, expected_cols in EXPECTED_TABLES.items():
            db_path = self.dataset_dir / db_name
            if not db_path.exists():
                issues.append(f"Missing SQLite database: {db_name}")
                continue
            table_name = db_name.replace(".sqlite", "")
            with self._connect(db_name) as conn:
                cols = [r["name"] for r in conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()]
                if not cols:
                    issues.append(f"Missing table '{table_name}' in {db_name}")
                    continue
                missing = [c for c in expected_cols if c not in cols]
                if missing:
                    issues.append(f"Table '{table_name}' missing columns: {missing}")
                cnt = conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0]
                table_counts[table_name] = int(cnt)
        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "table_counts": table_counts,
            "campaign_briefs_indexed": len(self._brief_index),
        }

    def _index_campaign_briefs(self) -> dict[str, Path]:
        index: dict[str, Path] = {}
        briefs_dir = self.dataset_dir / "campaign_briefs"
        if not briefs_dir.exists():
            return index
        for p in sorted(briefs_dir.glob("*.md")):
            text = p.read_text(encoding="utf-8")
            m = re.search(r"Campaign ID\*\*?\s*`([^`]+)`", text)
            if m:
                index[m.group(1)] = p
        return index

    def get_campaign_brief(self, campaign_id: str) -> dict[str, Any]:
        """Retrieve and parse the client's campaign brief markdown."""
        path = self._brief_index.get(campaign_id)
        if path is None:
            return {"campaign_id": campaign_id, "error": f"Campaign brief not found for '{campaign_id}'."}
        content = path.read_text(encoding="utf-8")
        parsed = parse_campaign_brief(campaign_id, path.name, content)
        return {
            "campaign_id": campaign_id,
            "brief_file": path.name,
            "parsed": parsed.model_dump(exclude={"raw_content"}),
            "content": content,
        }

    def _active_ad_limits_map(
        self, scope_ids: list[str], as_of: str
    ) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
        if not scope_ids:
            return {}, []
        placeholders = ",".join("?" for _ in scope_ids)
        with self._connect("ad_limits.sqlite") as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM ad_limits
                WHERE scope_id IN ({placeholders})
                  AND reported_on <= ?
                ORDER BY effective_on DESC, reported_on DESC, limit_id DESC
                """,
                [*scope_ids, as_of],
            ).fetchall()
        active: dict[tuple[str, str], dict[str, Any]] = {}
        upcoming: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            if d["effective_on"] <= as_of:
                key = (d["scope_id"], d["ad_id"])
                if key not in active:
                    active[key] = d
            else:
                upcoming.append(d)
        return active, upcoming

    def get_case_scopes_and_limits(self, case_id: str, as_of: str) -> dict[str, Any]:
        """Return all scopes for case_id (eligible and ineligible) and active/upcoming ad_limits at as_of."""
        with self._connect("case_scopes.sqlite") as conn:
            scopes = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id", (case_id,)
                ).fetchall()
            ]
        scope_ids = [s["scope_id"] for s in scopes]
        active_limits, upcoming_limits = self._active_ad_limits_map(scope_ids, as_of)
        return {
            "case_id": case_id,
            "as_of": as_of,
            "scopes": scopes,
            "active_ad_limits": list(active_limits.values()),
            "upcoming_ad_limits_reported_by_as_of": upcoming_limits,
        }

    def _latest_outcomes_for_deliveries(
        self, delivery_ids: list[str], as_of: str
    ) -> dict[str, list[dict[str, Any]]]:
        if not delivery_ids:
            return {}
        placeholders = ",".join("?" for _ in delivery_ids)
        with self._connect("outcome_reports.sqlite") as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM outcome_reports
                WHERE delivery_id IN ({placeholders})
                  AND reported_on <= ?
                ORDER BY reported_on DESC, report_id DESC
                """,
                [*delivery_ids, as_of],
            ).fetchall()
        latest_per_pair: dict[tuple[str, str], dict[str, Any]] = {}
        for r in rows:
            d = dict(r)
            k = (d["delivery_id"], d["event"])
            if k not in latest_per_pair:
                latest_per_pair[k] = d
        by_delivery: dict[str, list[dict[str, Any]]] = {}
        for d in latest_per_pair.values():
            by_delivery.setdefault(d["delivery_id"], []).append(d)
        return by_delivery

    def _latest_secondaries_for_deliveries(
        self, delivery_ids: list[str], as_of: str
    ) -> dict[str, list[dict[str, Any]]]:
        if not delivery_ids:
            return {}
        placeholders = ",".join("?" for _ in delivery_ids)
        with self._connect("secondary_reports.sqlite") as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM secondary_reports
                WHERE delivery_id IN ({placeholders})
                  AND reported_on <= ?
                ORDER BY reported_on DESC, report_id DESC
                """,
                [*delivery_ids, as_of],
            ).fetchall()
        latest_per_pair: dict[tuple[str, str], dict[str, Any]] = {}
        for r in rows:
            d = dict(r)
            k = (d["delivery_id"], d["metric"])
            if k not in latest_per_pair:
                latest_per_pair[k] = d
        by_delivery: dict[str, list[dict[str, Any]]] = {}
        for d in latest_per_pair.values():
            by_delivery.setdefault(d["delivery_id"], []).append(d)
        return by_delivery

    def get_performance_by_scope(
        self,
        case_id: str,
        as_of: str,
        objective: str,
        success_event: str,
        secondary_metric: str,
        secondary_operator: str,
        secondary_limit_pct: float,
        outcome_value_usd: Optional[float] = None,
        incentive_cost_usd: Optional[float] = None,
    ) -> dict[str, Any]:
        """
        Retrieve all deliveries for case_id up to as_of, join ads/outcomes/secondary metrics/limits,
        pool multi-delivery (scope_id, ad_id) pairs, and compute primary, secondary, and funnel metrics.
        """
        scopes_info = self.get_case_scopes_and_limits(case_id, as_of)
        scopes_by_id = {s["scope_id"]: s for s in scopes_info["scopes"]}
        scope_ids = list(scopes_by_id.keys())
        if not scope_ids:
            return {"case_id": case_id, "as_of": as_of, "candidates": [], "notes": ["No scopes found for case_id."]}

        placeholders = ",".join("?" for _ in scope_ids)
        with self._connect("delivery_report.sqlite") as conn:
            deliveries = [
                dict(r)
                for r in conn.execute(
                    f"""
                    SELECT * FROM delivery_report
                    WHERE scope_id IN ({placeholders})
                      AND delivery_date <= ?
                    ORDER BY scope_id, ad_id, delivery_date, delivery_id
                    """,
                    [*scope_ids, as_of],
                ).fetchall()
            ]

        delivery_ids = [d["delivery_id"] for d in deliveries]
        outcomes_by_del = self._latest_outcomes_for_deliveries(delivery_ids, as_of)
        secondaries_by_del = self._latest_secondaries_for_deliveries(delivery_ids, as_of)

        ad_ids = sorted({d["ad_id"] for d in deliveries})
        ads_by_id: dict[str, dict[str, Any]] = {}
        if ad_ids:
            ad_ph = ",".join("?" for _ in ad_ids)
            with self._connect("ads.sqlite") as conn:
                for r in conn.execute(f"SELECT * FROM ads WHERE ad_id IN ({ad_ph})", ad_ids).fetchall():
                    ads_by_id[r["ad_id"]] = dict(r)

        active_limits = {(l["scope_id"], l["ad_id"]): l for l in scopes_info["active_ad_limits"]}

        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for d in deliveries:
            grouped.setdefault((d["scope_id"], d["ad_id"]), []).append(d)

        candidates: list[dict[str, Any]] = []

        for (scope_id, ad_id), del_list in sorted(grouped.items()):
            scope = scopes_by_id[scope_id]
            ad = ads_by_id.get(ad_id, {})
            total_spend = round(sum(float(d["spend_usd"]) for d in del_list), 4)
            total_impr = sum(int(d["impressions"]) for d in del_list)
            total_clicks = sum(int(d["clicks"]) for d in del_list)

            matched_outcomes: list[dict[str, Any]] = []
            funnel_events: list[dict[str, Any]] = []
            for d in del_list:
                for o in outcomes_by_del.get(d["delivery_id"], []):
                    if o["event"] == success_event:
                        matched_outcomes.append(o)
                    else:
                        funnel_events.append(o)

            if len(matched_outcomes) == len(del_list) and len(matched_outcomes) > 0:
                if any(o["count"] is None for o in matched_outcomes):
                    outcome_status = "pending"
                    qualifying_outcomes: Optional[int] = None
                    outcome_settles_on = sorted({o["settles_on"] for o in matched_outcomes if o["settles_on"]})
                else:
                    outcome_status = "confirmed"
                    qualifying_outcomes = sum(int(o["count"]) for o in matched_outcomes)
                    outcome_settles_on = []
            elif len(matched_outcomes) > 0 and any(o["count"] is not None for o in matched_outcomes):
                outcome_status = "partial_window"
                qualifying_outcomes = sum(int(o["count"]) for o in matched_outcomes if o["count"] is not None)
                outcome_settles_on = sorted({o["settles_on"] for o in matched_outcomes if o["settles_on"]})
            else:
                outcome_status = "unavailable"
                qualifying_outcomes = None
                outcome_settles_on = []

            perf_bundle = compute_performance_bundle(
                impressions=total_impr,
                clicks=total_clicks,
                cost_usd=total_spend,
                conversions=qualifying_outcomes if outcome_status == "confirmed" else None,
                outcome_value_usd=outcome_value_usd,
                incentive_cost_usd=incentive_cost_usd,
            )

            primary_unit = "USD" if objective in ("cost_per_outcome", "net_value") else "count"
            primary_val: Optional[float] = None
            primary_status = outcome_status
            if outcome_status == "confirmed" and qualifying_outcomes is not None:
                if objective == "cost_per_outcome":
                    primary_val = compute_cpa(total_spend, qualifying_outcomes)
                    if primary_val is None:
                        primary_status = "unavailable"
                elif objective == "max_confirmed_outcomes":
                    primary_val = float(qualifying_outcomes)
                elif objective == "net_value":
                    primary_val = compute_net_value(
                        qualifying_outcomes, total_spend, outcome_value_usd, incentive_cost_usd
                    )
                    if primary_val is None:
                        primary_status = "unavailable"

            matched_sec: list[dict[str, Any]] = []
            other_sec: list[dict[str, Any]] = []
            for d in del_list:
                for s in secondaries_by_del.get(d["delivery_id"], []):
                    if s["metric"] == secondary_metric:
                        matched_sec.append(s)
                    else:
                        other_sec.append(s)

            sec_val: Optional[float] = None
            sec_meets: Optional[bool] = None
            sec_num_sum: Optional[int] = None
            sec_den_sum: Optional[int] = None
            sec_settles_on: list[str] = []

            if len(matched_sec) == len(del_list) and len(matched_sec) > 0:
                if any(s["numerator"] is None for s in matched_sec):
                    sec_status = "pending"
                    sec_settles_on = sorted({s["settles_on"] for s in matched_sec if s["settles_on"]})
                else:
                    sec_num_sum = sum(int(s["numerator"]) for s in matched_sec)
                    sec_den_sum = sum(int(s["denominator"]) for s in matched_sec)
                    sec_val = compute_secondary_rate_pct(sec_num_sum, sec_den_sum)
                    if sec_val is not None:
                        sec_status = "confirmed"
                        sec_meets = evaluate_secondary_limit(sec_val, secondary_operator, float(secondary_limit_pct))
                    else:
                        sec_status = "unavailable"
            else:
                sec_status = "unavailable"

            limit_row = active_limits.get((scope_id, ad_id))
            scope_cap = float(scope["max_spend_usd"]) if scope.get("max_spend_usd") is not None else None
            if not scope.get("eligible"):
                effective_cap = 0.0
            else:
                effective_cap = scope_cap
                if limit_row is not None:
                    if limit_row.get("max_spend_usd") is not None:
                        ad_cap = float(limit_row["max_spend_usd"])
                        effective_cap = ad_cap if effective_cap is None else min(effective_cap, ad_cap)
                    if limit_row.get("remaining_capacity") == 0:
                        effective_cap = 0.0

            candidates.append({
                "scope_id": scope_id,
                "ad_id": ad_id,
                "eligible": bool(scope.get("eligible")),
                "scope_details": {
                    "country": scope.get("country"),
                    "region": scope.get("region"),
                    "audience": scope.get("audience"),
                    "platform": scope.get("platform"),
                    "channel": scope.get("channel"),
                    "device": scope.get("device"),
                    "os": scope.get("os"),
                    "language": scope.get("language"),
                    "age_band": scope.get("age_band"),
                    "scope_max_spend_usd": scope_cap,
                },
                "ad_details": {
                    "ad_source": ad.get("ad_source"),
                    "brand": ad.get("brand"),
                    "ad_copy": ad.get("ad_copy"),
                    "cta": ad.get("cta"),
                    "media_path": ad.get("media_path"),
                },
                "delivery_ids": [d["delivery_id"] for d in del_list],
                "deliveries": del_list,
                "pooled_spend_usd": total_spend,
                "pooled_impressions": total_impr,
                "pooled_clicks": total_clicks,
                "qualifying_outcomes": qualifying_outcomes,
                "performance_bundle": perf_bundle,
                "outcome_reports": matched_outcomes,
                "funnel_reports": funnel_events,
                "outcome_settles_on": outcome_settles_on,
                "primary": {
                    "name": objective,
                    "value": primary_val,
                    "unit": primary_unit,
                    "status": primary_status,
                },
                "secondary": {
                    "name": secondary_metric,
                    "value": sec_val,
                    "unit": "percent",
                    "status": sec_status,
                    "operator": secondary_operator,
                    "limit": float(secondary_limit_pct),
                    "meets_limit": sec_meets,
                    "numerator": sec_num_sum,
                    "denominator": sec_den_sum,
                    "settles_on": sec_settles_on,
                },
                "secondary_reports": matched_sec,
                "other_secondary_reports": other_sec,
                "active_ad_limit": limit_row,
                "effective_max_spend_usd": effective_cap,
            })

        return {
            "case_id": case_id,
            "as_of": as_of,
            "objective": objective,
            "success_event": success_event,
            "outcome_value_usd": outcome_value_usd,
            "incentive_cost_usd": incentive_cost_usd,
            "scopes_summary": scopes_info["scopes"],
            "upcoming_ad_limits_reported_by_as_of": scopes_info["upcoming_ad_limits_reported_by_as_of"],
            "candidates": candidates,
        }

    def get_ab_tests(
        self,
        case_id: str,
        campaign_id: str,
        as_of: str,
        objective: str = "cost_per_outcome",
        success_event: Optional[str] = None,
        secondary_metric: Optional[str] = None,
        secondary_operator: Optional[str] = None,
        secondary_limit_pct: Optional[float] = None,
    ) -> dict[str, Any]:
        """Retrieve completed A/B comparisons reported by as_of with deterministic validity/confounding analysis."""
        with self._connect("case_scopes.sqlite") as conn:
            case_scope_ids = [
                r["scope_id"]
                for r in conn.execute("SELECT scope_id FROM case_scopes WHERE case_id = ?", (case_id,)).fetchall()
            ]
        with self._connect("ads.sqlite") as conn:
            campaign_ad_ids = [
                r["ad_id"]
                for r in conn.execute("SELECT ad_id FROM ads WHERE campaign_id = ?", (campaign_id,)).fetchall()
            ]

        case_delivery_ids: set[str] = set()
        campaign_delivery_ids: set[str] = set()
        with self._connect("delivery_report.sqlite") as conn:
            if case_scope_ids:
                ph = ",".join("?" for _ in case_scope_ids)
                for r in conn.execute(
                    f"SELECT delivery_id FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date <= ?",
                    [*case_scope_ids, as_of],
                ).fetchall():
                    case_delivery_ids.add(r["delivery_id"])
            if campaign_ad_ids:
                ph = ",".join("?" for _ in campaign_ad_ids)
                for r in conn.execute(
                    f"SELECT delivery_id FROM delivery_report WHERE ad_id IN ({ph}) AND delivery_date <= ?",
                    [*campaign_ad_ids, as_of],
                ).fetchall():
                    campaign_delivery_ids.add(r["delivery_id"])

        relevant_del_ids = sorted(case_delivery_ids | campaign_delivery_ids)
        if not relevant_del_ids:
            return {"case_id": case_id, "campaign_id": campaign_id, "as_of": as_of, "comparisons": []}

        ph = ",".join("?" for _ in relevant_del_ids)
        with self._connect("ab_tests.sqlite") as conn:
            comp_ids = [
                r["comparison_id"]
                for r in conn.execute(
                    f"""
                    SELECT DISTINCT comparison_id FROM ab_tests
                    WHERE delivery_id IN ({ph}) AND reported_on <= ?
                    ORDER BY comparison_id
                    """,
                    [*relevant_del_ids, as_of],
                ).fetchall()
            ]
            if not comp_ids:
                return {"case_id": case_id, "campaign_id": campaign_id, "as_of": as_of, "comparisons": []}
            c_ph = ",".join("?" for _ in comp_ids)
            ab_rows = [
                dict(r)
                for r in conn.execute(
                    f"""
                    SELECT * FROM ab_tests
                    WHERE comparison_id IN ({c_ph}) AND reported_on <= ?
                    ORDER BY comparison_id, arm_id, delivery_id
                    """,
                    [*comp_ids, as_of],
                ).fetchall()
            ]

        all_ab_del_ids = sorted({r["delivery_id"] for r in ab_rows})
        d_ph = ",".join("?" for _ in all_ab_del_ids)
        with self._connect("delivery_report.sqlite") as conn:
            del_map = {
                r["delivery_id"]: dict(r)
                for r in conn.execute(
                    f"SELECT * FROM delivery_report WHERE delivery_id IN ({d_ph})", all_ab_del_ids
                ).fetchall()
            }
        scope_ids = sorted({d["scope_id"] for d in del_map.values()})
        scope_map: dict[str, Any] = {}
        if scope_ids:
            s_ph = ",".join("?" for _ in scope_ids)
            with self._connect("case_scopes.sqlite") as conn:
                scope_map = {
                    r["scope_id"]: dict(r)
                    for r in conn.execute(
                        f"SELECT * FROM case_scopes WHERE scope_id IN ({s_ph})", scope_ids
                    ).fetchall()
                }
        outcomes_map = self._latest_outcomes_for_deliveries(all_ab_del_ids, as_of)
        secondaries_map = self._latest_secondaries_for_deliveries(all_ab_del_ids, as_of)

        by_comp: dict[str, list[dict[str, Any]]] = {}
        for r in ab_rows:
            by_comp.setdefault(r["comparison_id"], []).append(r)

        comparisons_out: list[dict[str, Any]] = []
        for comp_id, rows in by_comp.items():
            arms_grouped: dict[str, list[dict[str, Any]]] = {}
            for r in rows:
                arms_grouped.setdefault(r["arm_id"], []).append(r)

            arms_summary = []
            involves_case_delivery = False
            for arm_id, arm_rows in sorted(arms_grouped.items()):
                del_ids = [ar["delivery_id"] for ar in arm_rows]
                if any(did in case_delivery_ids for did in del_ids):
                    involves_case_delivery = True
                dels = [del_map[did] for did in del_ids if did in del_map]
                arm_spend = round(sum(float(d["spend_usd"]) for d in dels), 4)
                arm_outcomes = [o for did in del_ids for o in outcomes_map.get(did, [])]
                arm_secs = [s for did in del_ids for s in secondaries_map.get(did, [])]
                pooled_event_count = None
                if success_event:
                    matching_o = [o for o in arm_outcomes if o["event"] == success_event]
                    if len(matching_o) == len(del_ids) and matching_o and all(o["count"] is not None for o in matching_o):
                        pooled_event_count = sum(int(o["count"]) for o in matching_o)
                pooled_sec_pct = None
                pooled_sec_meets = None
                if secondary_metric:
                    matching_s = [s for s in arm_secs if s["metric"] == secondary_metric]
                    if len(matching_s) == len(del_ids) and matching_s and all(s["numerator"] is not None for s in matching_s):
                        num = sum(int(s["numerator"]) for s in matching_s)
                        den = sum(int(s["denominator"]) for s in matching_s)
                        pooled_sec_pct = compute_secondary_rate_pct(num, den)
                        if pooled_sec_pct is not None and secondary_operator and secondary_limit_pct is not None:
                            pooled_sec_meets = evaluate_secondary_limit(
                                pooled_sec_pct, secondary_operator, float(secondary_limit_pct)
                            )
                arms_summary.append({
                    "arm_id": arm_id,
                    "delivery_ids": del_ids,
                    "ad_ids": sorted({d["ad_id"] for d in dels}),
                    "scopes": [scope_map.get(d["scope_id"]) for d in dels],
                    "pooled_spend_usd": arm_spend,
                    "pooled_success_event_count": pooled_event_count,
                    "pooled_cost_per_outcome": compute_cpa(arm_spend, pooled_event_count),
                    "pooled_secondary_pct": pooled_sec_pct,
                    "pooled_secondary_meets_limit": pooled_sec_meets,
                    "assignment_method": arm_rows[0]["assignment_method"],
                    "changed_element": arm_rows[0]["changed_element"],
                    "held_fixed": arm_rows[0]["held_fixed"],
                    "reported_on": arm_rows[0]["reported_on"],
                    "outcome_reports": arm_outcomes,
                    "secondary_reports": arm_secs,
                })

            comp_obj = {
                "comparison_id": comp_id,
                "involves_this_case_deliveries": involves_case_delivery,
                "relevance_scope": "current_case" if involves_case_delivery else "same_campaign_historical",
                "arms": arms_summary,
            }
            comp_obj["validity_analysis"] = analyze_ab_comparison(comp_obj, objective=objective)
            comparisons_out.append(comp_obj)

        comparisons_out.sort(key=lambda c: (not c["involves_this_case_deliveries"], c["comparison_id"]))
        return {"case_id": case_id, "campaign_id": campaign_id, "as_of": as_of, "comparisons": comparisons_out}

    def compare_alternatives(
        self,
        case_id: str,
        as_of: str,
        objective: str,
        success_event: str,
        secondary_metric: str,
        secondary_operator: str,
        secondary_limit_pct: float,
        outcome_value_usd: Optional[float] = None,
        incentive_cost_usd: Optional[float] = None,
    ) -> dict[str, Any]:
        """Deterministically compare and rank eligible alternatives per scope."""
        perf = self.get_performance_by_scope(
            case_id=case_id,
            as_of=as_of,
            objective=objective,
            success_event=success_event,
            secondary_metric=secondary_metric,
            secondary_operator=secondary_operator,
            secondary_limit_pct=secondary_limit_pct,
            outcome_value_usd=outcome_value_usd,
            incentive_cost_usd=incentive_cost_usd,
        )
        return compare_candidate_alternatives(perf["candidates"], objective=objective)

    def recommend_budget_allocation(
        self,
        case_id: str,
        as_of: str,
        budget_usd: float,
        objective: str,
        success_event: str,
        secondary_metric: str,
        secondary_operator: str,
        secondary_limit_pct: float,
        outcome_value_usd: Optional[float] = None,
        incentive_cost_usd: Optional[float] = None,
    ) -> dict[str, Any]:
        """Compute deterministic optimal budget allocations respecting eligibility, caps, and limits."""
        perf = self.get_performance_by_scope(
            case_id=case_id,
            as_of=as_of,
            objective=objective,
            success_event=success_event,
            secondary_metric=secondary_metric,
            secondary_operator=secondary_operator,
            secondary_limit_pct=secondary_limit_pct,
            outcome_value_usd=outcome_value_usd,
            incentive_cost_usd=incentive_cost_usd,
        )
        return optimize_budget_allocation(
            budget_usd=budget_usd,
            objective=objective,
            candidates=perf["candidates"],
            scopes_summary=perf["scopes_summary"],
        )

    def get_case_evidence_bundle(
        self,
        case_id: str,
        campaign_id: str,
        as_of: str,
        budget_usd: float,
        objective: str,
        success_event: str,
        secondary_metric: str,
        secondary_operator: str,
        secondary_limit_pct: float,
        outcome_value_usd: Optional[float] = None,
        incentive_cost_usd: Optional[float] = None,
    ) -> dict[str, Any]:
        """Consolidated as_of-aware retrieval: brief, compact performance, optimal allocation, A/B tests, ads, and video segments."""
        brief = self.get_campaign_brief(campaign_id)
        perf = self.get_performance_by_scope(
            case_id=case_id,
            as_of=as_of,
            objective=objective,
            success_event=success_event,
            secondary_metric=secondary_metric,
            secondary_operator=secondary_operator,
            secondary_limit_pct=secondary_limit_pct,
            outcome_value_usd=outcome_value_usd,
            incentive_cost_usd=incentive_cost_usd,
        )
        opt = optimize_budget_allocation(
            budget_usd=budget_usd,
            objective=objective,
            candidates=perf["candidates"],
            scopes_summary=perf["scopes_summary"],
        )
        ab = self.get_ab_tests(
            case_id=case_id,
            campaign_id=campaign_id,
            as_of=as_of,
            objective=objective,
            success_event=success_event,
            secondary_metric=secondary_metric,
            secondary_operator=secondary_operator,
            secondary_limit_pct=secondary_limit_pct,
        )
        ads_info = self.get_ads_and_peer_benchmarks(campaign_id=campaign_id, as_of=as_of)

        # Video segments for deliveries in this case or peer video deliveries
        case_del_ids = [did for c in perf["candidates"] for did in c["delivery_ids"]]
        video_segments: list[dict[str, Any]] = []
        for did in case_del_ids:
            segs = self.get_video_segments(did, as_of)["segments"]
            if segs:
                video_segments.extend(segs)

        compact_cands = [
            {
                "scope_id": c["scope_id"],
                "ad_id": c["ad_id"],
                "eligible": c["eligible"],
                "scope_details": c["scope_details"],
                "ad_details": c["ad_details"],
                "delivery_ids": c["delivery_ids"],
                "pooled_spend_usd": c["pooled_spend_usd"],
                "pooled_impressions": c["pooled_impressions"],
                "pooled_clicks": c["pooled_clicks"],
                "qualifying_outcomes": c["qualifying_outcomes"],
                "performance_bundle": c["performance_bundle"],
                "outcome_report_ids": [o["report_id"] for o in c.get("outcome_reports", [])],
                "funnel_reports": [
                    {"report_id": f["report_id"], "event": f["event"], "count": f["count"], "settles_on": f["settles_on"]}
                    for f in c.get("funnel_reports", [])
                ],
                "outcome_settles_on": c["outcome_settles_on"],
                "primary": c["primary"],
                "secondary": c["secondary"],
                "secondary_report_ids": [s["report_id"] for s in c.get("secondary_reports", [])],
                "other_secondary_reports": [
                    {"report_id": s["report_id"], "metric": s["metric"], "numerator": s["numerator"], "denominator": s["denominator"], "window_days": s["window_days"], "settles_on": s["settles_on"]}
                    for s in c.get("other_secondary_reports", [])
                ],
                "active_ad_limit": c["active_ad_limit"],
                "effective_max_spend_usd": c["effective_max_spend_usd"],
            }
            for c in perf["candidates"]
        ]

        return {
            "case_id": case_id,
            "campaign_id": campaign_id,
            "as_of": as_of,
            "brief": brief.get("parsed"),
            "scopes_summary": perf["scopes_summary"],
            "upcoming_ad_limits_reported_by_as_of": perf.get("upcoming_ad_limits_reported_by_as_of", []),
            "candidates": compact_cands,
            "recommended_allocation": opt,
            "ab_tests": ab["comparisons"],
            "campaign_and_peer_ads": ads_info["ads"],
            "peer_performance": ads_info["peer_performance"],
            "case_video_segments": video_segments,
        }

    def check_proposed_test_feasibility(
        self,
        arm_cost_usd: float,
        num_arms: int = 2,
        one_time_fee_usd: float = 0.0,
        available_for_test_usd: float = 0.0,
        as_of: Optional[str] = None,
        test_needed_by: Optional[str] = None,
        delivery_days: int = 0,
        reporting_wait_days: int = 0,
    ) -> dict[str, Any]:
        """Deterministically check whether a proposed future A/B test fits budget and timeline."""
        return evaluate_proposed_test_feasibility(
            arm_cost_usd=arm_cost_usd,
            num_arms=num_arms,
            one_time_fee_usd=one_time_fee_usd,
            available_for_test_usd=available_for_test_usd,
            as_of=as_of,
            test_needed_by=test_needed_by,
            delivery_days=delivery_days,
            reporting_wait_days=reporting_wait_days,
        )

    def get_ads_and_peer_benchmarks(self, campaign_id: str, as_of: str) -> dict[str, Any]:
        """Return all client and peer ads for campaign_id plus peer delivery/outcome/secondary metrics by as_of."""
        with self._connect("ads.sqlite") as conn:
            ads = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_source, ad_id", (campaign_id,)
                ).fetchall()
            ]
        peer_ad_ids = [a["ad_id"] for a in ads if a["ad_source"] == "peer"]
        peer_performance: list[dict[str, Any]] = []
        if peer_ad_ids:
            ph = ",".join("?" for _ in peer_ad_ids)
            with self._connect("delivery_report.sqlite") as conn:
                peer_dels = [
                    dict(r)
                    for r in conn.execute(
                        f"SELECT * FROM delivery_report WHERE ad_id IN ({ph}) AND delivery_date <= ?",
                        [*peer_ad_ids, as_of],
                    ).fetchall()
                ]
            del_ids = [d["delivery_id"] for d in peer_dels]
            scope_ids = sorted({d["scope_id"] for d in peer_dels})
            scope_map: dict[str, Any] = {}
            if scope_ids:
                sph = ",".join("?" for _ in scope_ids)
                with self._connect("case_scopes.sqlite") as conn:
                    scope_map = {
                        r["scope_id"]: dict(r)
                        for r in conn.execute(
                            f"SELECT * FROM case_scopes WHERE scope_id IN ({sph})", scope_ids
                        ).fetchall()
                    }
            outcomes = self._latest_outcomes_for_deliveries(del_ids, as_of)
            secondaries = self._latest_secondaries_for_deliveries(del_ids, as_of)
            for d in peer_dels:
                del_outcomes = outcomes.get(d["delivery_id"], [])
                confirmed_outs = [o["count"] for o in del_outcomes if o["stage"] == "outcome" and o["count"] is not None]
                primary_out = confirmed_outs[0] if len(confirmed_outs) == 1 else None
                peer_performance.append({
                    "delivery": d,
                    "scope": scope_map.get(d["scope_id"]),
                    "performance_bundle": compute_performance_bundle(
                        impressions=d["impressions"],
                        clicks=d["clicks"],
                        cost_usd=d["spend_usd"],
                        conversions=primary_out,
                    ),
                    "outcome_reports": del_outcomes,
                    "secondary_reports": secondaries.get(d["delivery_id"], []),
                })
        return {
            "campaign_id": campaign_id,
            "as_of": as_of,
            "ads": ads,
            "peer_performance": peer_performance,
        }

    def get_video_segments(self, ad_id_or_delivery_id: str, as_of: str) -> dict[str, Any]:
        """Return timestamped video segment metrics (playbacks, retention, CTA clicks) reported by as_of."""
        delivery_ids: list[str] = []
        if ad_id_or_delivery_id.startswith("delivery_"):
            delivery_ids = [ad_id_or_delivery_id]
        else:
            with self._connect("delivery_report.sqlite") as conn:
                delivery_ids = [
                    r["delivery_id"]
                    for r in conn.execute(
                        "SELECT delivery_id FROM delivery_report WHERE ad_id = ? AND delivery_date <= ? ORDER BY delivery_id",
                        (ad_id_or_delivery_id, as_of),
                    ).fetchall()
                ]
        if not delivery_ids:
            return {"query": ad_id_or_delivery_id, "as_of": as_of, "segments": []}
        ph = ",".join("?" for _ in delivery_ids)
        with self._connect("video_segment_metrics.sqlite") as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    f"""
                    SELECT * FROM video_segment_metrics
                    WHERE delivery_id IN ({ph}) AND reported_on <= ?
                    ORDER BY delivery_id, segment_start_ms
                    """,
                    [*delivery_ids, as_of],
                ).fetchall()
            ]
        for r in rows:
            s_ms = int(r["segment_start_ms"])
            e_ms = int(r["segment_end_ms"])
            r["start_timestamp"] = format_timestamp_ms(s_ms)
            r["end_timestamp"] = format_timestamp_ms(e_ms)
            if r["playbacks_at_start"] > 0:
                r["retention_pct"] = round(100.0 * r["playbacks_at_end"] / r["playbacks_at_start"], 2)
                if r["cta_clicks"] is not None:
                    r["cta_click_rate_pct"] = round(100.0 * r["cta_clicks"] / r["playbacks_at_start"], 2)
        return {"query": ad_id_or_delivery_id, "as_of": as_of, "segments": rows}

    def inspect_ad_media(self, ad_id: str, focus_question: str = "") -> dict[str, Any]:
        """Inspect an ad's image (.jpg) or video (.mp4) using the Gemini VLM Creative Inspector."""
        if self.vlm_inspector is None:
            return {"ad_id": ad_id, "error": "VLM inspector is not configured."}
        with self._connect("ads.sqlite") as conn:
            row = conn.execute("SELECT * FROM ads WHERE ad_id = ?", (ad_id,)).fetchone()
        if row is None:
            return {"ad_id": ad_id, "error": f"Ad {ad_id} not found."}
        ad = dict(row)
        return self.vlm_inspector.inspect_media(
            ad_id=ad_id,
            media_rel_path=ad["media_path"],
            ad_copy=ad.get("ad_copy") or "",
            cta=ad.get("cta") or "",
            focus_question=focus_question,
        )

    def verify_plan_constraints(
        self,
        case_id: str,
        as_of: str,
        budget_usd: float,
        objective: str,
        success_event: str,
        secondary_metric: str,
        secondary_operator: str,
        secondary_limit_pct: float,
        allocations: list[dict[str, Any]],
        unallocated_budget_usd: float,
        outcome_value_usd: Optional[float] = None,
        incentive_cost_usd: Optional[float] = None,
        decision_metrics: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Deterministically verify allocations, caps, budget, secondary limits, and optional metric math."""
        perf = self.get_performance_by_scope(
            case_id=case_id,
            as_of=as_of,
            objective=objective,
            success_event=success_event,
            secondary_metric=secondary_metric,
            secondary_operator=secondary_operator,
            secondary_limit_pct=secondary_limit_pct,
            outcome_value_usd=outcome_value_usd,
            incentive_cost_usd=incentive_cost_usd,
        )
        cand_map = {(c["scope_id"], c["ad_id"]): c for c in perf["candidates"]}
        scopes_map = {s["scope_id"]: s for s in perf["scopes_summary"]}

        errors: list[str] = []
        warnings: list[str] = []
        spend_by_scope: dict[str, float] = {}
        total_alloc = 0.0

        for idx, alloc in enumerate(allocations):
            ad_id = alloc.get("ad_variant_id")
            scope_id = (alloc.get("scope") or {}).get("scope_id")
            amt = float(alloc.get("allocation_usd") or 0.0)
            total_alloc += amt

            if amt <= 0:
                errors.append(f"Allocation[{idx}] for ({ad_id}, {scope_id}) has non-positive amount {amt}.")
                continue
            scope = scopes_map.get(scope_id)
            if scope is None:
                errors.append(f"Allocation[{idx}] uses unknown scope_id '{scope_id}' for case '{case_id}'.")
                continue
            if not scope.get("eligible"):
                errors.append(f"Allocation[{idx}] funds ineligible scope '{scope_id}'.")
                continue

            spend_by_scope[scope_id] = spend_by_scope.get(scope_id, 0.0) + amt
            scope_cap = scope.get("max_spend_usd")
            if scope_cap is not None and spend_by_scope[scope_id] > float(scope_cap) + 1e-6:
                errors.append(
                    f"Scope '{scope_id}' total allocated ${spend_by_scope[scope_id]} exceeds scope cap ${scope_cap}."
                )

            cand = cand_map.get((scope_id, ad_id))
            if cand is None:
                warnings.append(
                    f"Allocation[{idx}] funds ({ad_id}, {scope_id}) which has no historical delivery in this scope."
                )
            else:
                eff_cap = cand.get("effective_max_spend_usd")
                if eff_cap is not None and amt > float(eff_cap) + 1e-6:
                    errors.append(
                        f"Allocation[{idx}] ({ad_id}, {scope_id})=${amt} exceeds effective cap ${eff_cap}."
                    )
                sec = cand["secondary"]
                if sec["status"] == "confirmed" and sec["meets_limit"] is False:
                    errors.append(
                        f"Allocation[{idx}] ({ad_id}, {scope_id}) violates secondary limit: "
                        f"{sec['name']}={sec['value']}% {sec['operator']} {sec['limit']}%."
                    )
                elif sec["status"] != "confirmed":
                    warnings.append(
                        f"Allocation[{idx}] ({ad_id}, {scope_id}) has non-confirmed secondary status '{sec['status']}'."
                    )
                if cand["primary"]["status"] != "confirmed":
                    warnings.append(
                        f"Allocation[{idx}] ({ad_id}, {scope_id}) has non-confirmed primary status '{cand['primary']['status']}'."
                    )

        if total_alloc > float(budget_usd) + 1e-6:
            errors.append(f"Total allocated ${total_alloc:.2f} exceeds request budget ${budget_usd:.2f}.")
        expected_unalloc = round(float(budget_usd) - total_alloc, 4)
        if abs(expected_unalloc - float(unallocated_budget_usd)) > 1e-3:
            errors.append(
                f"unallocated_budget_usd ({unallocated_budget_usd}) does not equal budget - allocated ({expected_unalloc})."
            )

        if decision_metrics:
            for dm in decision_metrics:
                ad_id = dm.get("ad_variant_id")
                scope_id = (dm.get("scope") or {}).get("scope_id")
                cand = cand_map.get((scope_id, ad_id))
                if cand is None:
                    continue
                exp_p = cand["primary"]
                exp_s = cand["secondary"]
                p = dm.get("primary") or {}
                s = dm.get("secondary") or {}
                if exp_p["value"] is not None and p.get("value") is not None:
                    if abs(float(p["value"]) - float(exp_p["value"])) > 0.15:
                        errors.append(
                            f"decision_metrics primary mismatch for ({ad_id}, {scope_id}): "
                            f"got {p['value']}, expected {exp_p['value']}."
                        )
                if exp_s["value"] is not None and s.get("value") is not None:
                    if abs(float(s["value"]) - float(exp_s["value"])) > 0.15:
                        errors.append(
                            f"decision_metrics secondary mismatch for ({ad_id}, {scope_id}): "
                            f"got {s['value']}, expected {exp_s['value']}."
                        )
                    if s.get("meets_limit") is not None and s["meets_limit"] != exp_s["meets_limit"]:
                        errors.append(
                            f"decision_metrics meets_limit mismatch for ({ad_id}, {scope_id}): "
                            f"got {s['meets_limit']}, expected {exp_s['meets_limit']}."
                        )

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "total_allocated_usd": round(total_alloc, 4),
            "expected_unallocated_budget_usd": expected_unalloc,
        }
