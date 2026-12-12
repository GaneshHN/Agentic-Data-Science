"""Whole-agent evaluator: deterministic DB/constraint audits + Gemini LLM-as-a-Judge."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from tqdm import tqdm

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_tools import MarketingDataToolkit
from schemas import CampaignPlanOutput


class JudgeVerdict(BaseModel):
    evidence_grounded: bool
    reasoning_sound: bool
    creative_and_ab_aligned: bool
    verdict: Literal["PASS", "WARN", "FAIL"]
    notes: str = Field(description="Concise 1-2 sentence explanation of the evaluation verdict.")


class GroundTruthAuditor:
    """Checks evidence source_ids, cutoff dates, metric math, and allocation constraints against SQLite."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir
        self.toolkit = MarketingDataToolkit(dataset_dir=dataset_dir, vlm_inspector=None)
        self._source_dates = self._index_source_dates()

    def _index_source_dates(self) -> dict[str, Optional[str]]:
        """Map every known source_id in the dataset to its reported_on/effective_on date (or None if timeless)."""
        dates: dict[str, Optional[str]] = {}
        queries = [
            ("case_scopes.sqlite", "SELECT scope_id, NULL AS dt FROM case_scopes"),
            ("ads.sqlite", "SELECT ad_id, NULL AS dt FROM ads"),
            ("delivery_report.sqlite", "SELECT delivery_id, delivery_date AS dt FROM delivery_report"),
            ("outcome_reports.sqlite", "SELECT report_id, reported_on AS dt FROM outcome_reports"),
            ("secondary_reports.sqlite", "SELECT report_id, reported_on AS dt FROM secondary_reports"),
            ("ad_limits.sqlite", "SELECT limit_id, reported_on AS dt FROM ad_limits"),
            ("ab_tests.sqlite", "SELECT DISTINCT comparison_id, reported_on AS dt FROM ab_tests"),
            ("video_segment_metrics.sqlite", "SELECT segment_report_id, reported_on AS dt FROM video_segment_metrics"),
        ]
        for db_name, sql in queries:
            with closing(sqlite3.connect(f"file:{self.dataset_dir / db_name}?mode=ro", uri=True)) as conn:
                for sid, dt in conn.execute(sql).fetchall():
                    dates[str(sid)] = str(dt) if dt is not None else None
        return dates

    def audit_case(
        self,
        req: dict[str, str],
        pred_row: dict[str, str],
        trace: Optional[dict[str, Any]],
        gold_row: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
        case_id = req["case_id"]
        as_of = req["as_of"]
        budget_usd = float(req["budget_usd"])
        outcome_val = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
        incentive_cost = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else None
        sec_limit = float(req["secondary_limit_pct"])

        errors: list[str] = []
        warnings: list[str] = []

        # 1. Schema & JSON parse check
        try:
            plan = CampaignPlanOutput(
                allocations_json=json.loads(pred_row["allocations_json"]),
                unallocated_budget_usd=float(pred_row["unallocated_budget_usd"]),
                decision_metrics_json=json.loads(pred_row["decision_metrics_json"]),
                creative_recommendations_json=json.loads(pred_row["creative_recommendations_json"]),
                comparisons_json=json.loads(pred_row["comparisons_json"]),
                evidence_refs_json=json.loads(pred_row["evidence_refs_json"]),
                rationale=pred_row["rationale"],
            )
        except Exception as exc:
            return {
                "case_id": case_id,
                "det_verdict": "FAIL",
                "errors": [f"JSON/Schema validation error: {exc}"],
                "warnings": [],
                "gold_match": None,
            }

        # 2. Evidence & Trace checks
        tools_called = set((trace or {}).get("tools_called") or [])
        if trace is None:
            warnings.append("No agent trace file found.")
        else:
            if "get_campaign_brief" not in tools_called:
                warnings.append("Agent did not call get_campaign_brief.")
            if "get_performance_by_scope" not in tools_called:
                errors.append("Agent did not call get_performance_by_scope.")
            q_lower = req["question"].lower()
            if any(w in q_lower for w in ("video", "image", "opening", "frame", "shot", "cup", "still")):
                if "inspect_ad_media" not in tools_called and "get_video_segments" not in tools_called:
                    warnings.append("Question references visual/video details without inspect_ad_media or get_video_segments.")

        # Validate every cited source_id exists and does not leak future data (> as_of)
        for ref in plan.evidence_refs_json:
            sid = ref.source_id
            if sid == case_id or sid == req["campaign_id"]:
                continue
            if sid not in self._source_dates:
                warnings.append(f"Cited unknown source_id '{sid}'.")
            else:
                dt = self._source_dates[sid]
                if dt is not None and dt > as_of:
                    errors.append(f"Temporal leakage: cited '{sid}' with date {dt} > as_of {as_of}.")

        # 3. Decision & Constraint check
        constraint_res = self.toolkit.verify_plan_constraints(
            case_id=case_id,
            as_of=as_of,
            budget_usd=budget_usd,
            objective=req["objective"],
            success_event=req["success_event"],
            secondary_metric=req["secondary_metric"],
            secondary_operator=req["secondary_operator"],
            secondary_limit_pct=sec_limit,
            allocations=[a.model_dump() for a in plan.allocations_json],
            unallocated_budget_usd=plan.unallocated_budget_usd,
            outcome_value_usd=outcome_val,
            incentive_cost_usd=incentive_cost,
        )
        errors.extend(constraint_res["errors"])
        warnings.extend(constraint_res["warnings"])

        # 4. Reasoning: Metric Math & A/B Comparison checks
        perf = self.toolkit.get_performance_by_scope(
            case_id=case_id,
            as_of=as_of,
            objective=req["objective"],
            success_event=req["success_event"],
            secondary_metric=req["secondary_metric"],
            secondary_operator=req["secondary_operator"],
            secondary_limit_pct=sec_limit,
            outcome_value_usd=outcome_val,
            incentive_cost_usd=incentive_cost,
        )
        cand_map = {(c["scope_id"], c["ad_id"]): c for c in perf["candidates"]}
        for dm in plan.decision_metrics_json:
            cand = cand_map.get((dm.scope.scope_id, dm.ad_variant_id))
            if cand is None:
                continue
            exp_p = cand["primary"]
            exp_s = cand["secondary"]
            if dm.primary.status != exp_p["status"]:
                warnings.append(
                    f"Metric status mismatch for ({dm.ad_variant_id}, {dm.scope.scope_id}): "
                    f"got primary={dm.primary.status}, expected={exp_p['status']}."
                )
            elif exp_p["value"] is not None and dm.primary.value is not None:
                if abs(float(dm.primary.value) - float(exp_p["value"])) > 0.15:
                    errors.append(
                        f"Primary metric value mismatch for ({dm.ad_variant_id}, {dm.scope.scope_id}): "
                        f"got {dm.primary.value}, expected {exp_p['value']}."
                    )
            if dm.secondary.status != exp_s["status"]:
                warnings.append(
                    f"Secondary status mismatch for ({dm.ad_variant_id}, {dm.scope.scope_id}): "
                    f"got {dm.secondary.status}, expected {exp_s['status']}."
                )
            elif exp_s["value"] is not None and dm.secondary.value is not None:
                if abs(float(dm.secondary.value) - float(exp_s["value"])) > 0.15:
                    errors.append(
                        f"Secondary metric value mismatch for ({dm.ad_variant_id}, {dm.scope.scope_id}): "
                        f"got {dm.secondary.value}%, expected {exp_s['value']}%."
                    )
                if dm.secondary.meets_limit != exp_s["meets_limit"]:
                    errors.append(
                        f"Secondary meets_limit mismatch for ({dm.ad_variant_id}, {dm.scope.scope_id})."
                    )

        ab_data = self.toolkit.get_ab_tests(case_id=case_id, campaign_id=req["campaign_id"], as_of=as_of)
        valid_comp_ids = {c["comparison_id"] for c in ab_data["comparisons"]}
        for comp in plan.comparisons_json:
            if comp.status == "analyzed":
                if not comp.comparison_id or comp.comparison_id not in valid_comp_ids:
                    errors.append(f"Analyzed comparison references invalid/future comparison_id '{comp.comparison_id}'.")
            elif comp.status == "proposed":
                if comp.estimated_cost_usd is not None and comp.available_for_test_usd is not None and comp.fits_budget is not None:
                    expected_fits = comp.estimated_cost_usd <= comp.available_for_test_usd + 1e-6
                    if comp.fits_budget != expected_fits:
                        errors.append(
                            f"Proposed test fits_budget={comp.fits_budget} contradicts "
                            f"estimated_cost={comp.estimated_cost_usd} vs available={comp.available_for_test_usd}."
                        )

        # 5. Optional comparison with gold worked sample
        gold_match: Optional[dict[str, Any]] = None
        if gold_row is not None:
            gold_allocs = {
                (a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"])
                for a in json.loads(gold_row["allocations_json"])
            }
            pred_allocs = {
                (a.ad_variant_id, a.scope.scope_id): float(a.allocation_usd)
                for a in plan.allocations_json
            }
            exact_alloc = gold_allocs == pred_allocs
            gold_unalloc = float(gold_row["unallocated_budget_usd"])
            exact_unalloc = abs(plan.unallocated_budget_usd - gold_unalloc) <= 1e-3
            if not exact_alloc:
                warnings.append(f"Allocation differs from gold sample: pred={pred_allocs} vs gold={gold_allocs}.")
            gold_match = {
                "exact_alloc": exact_alloc,
                "exact_unalloc": exact_unalloc,
            }

        det_verdict = "FAIL" if errors else ("WARN" if warnings else "PASS")
        return {
            "case_id": case_id,
            "det_verdict": det_verdict,
            "errors": errors,
            "warnings": warnings,
            "tools_called": sorted(tools_called),
            "gold_match": gold_match,
            "perf_summary": [
                {
                    "scope_id": c["scope_id"],
                    "ad_id": c["ad_id"],
                    "eligible": c["eligible"],
                    "primary": c["primary"],
                    "secondary": c["secondary"],
                    "effective_max_spend_usd": c["effective_max_spend_usd"],
                }
                for c in perf["candidates"]
            ],
        }


def run_llm_judge(
    client: genai.Client,
    model: str,
    req: dict[str, str],
    pred_row: dict[str, str],
    audit: dict[str, Any],
) -> JudgeVerdict:
    prompt = (
        "You are auditing an AI marketing-planner agent's decision.\n"
        f"Request:\n{json.dumps(req, indent=2, ensure_ascii=False)}\n\n"
        f"Ground-Truth Scope Performance Summary (at as_of={req['as_of']}):\n"
        f"{json.dumps(audit.get('perf_summary', []), indent=2, ensure_ascii=False)}\n\n"
        f"Deterministic Audit Result:\n{json.dumps({'det_verdict': audit['det_verdict'], 'errors': audit['errors'], 'warnings': audit['warnings']}, indent=2)}\n\n"
        f"Agent Output Row:\n{json.dumps(pred_row, indent=2, ensure_ascii=False)}\n\n"
        "Judge strictly:\n"
        "1. `evidence_grounded`: Did the agent rely on valid evidence up to as_of without fabricating numbers?\n"
        "2. `reasoning_sound`: Does the rationale directly answer the client's question and match the metric math?\n"
        "3. `creative_and_ab_aligned`: Are creative recommendations and A/B comparisons/proposals well-supported and aligned with the prompt?\n"
        "Set `verdict` to PASS, WARN, or FAIL (always FAIL if deterministic errors exist)."
    )
    for attempt in range(4):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=JudgeVerdict,
                ),
            )
            return JudgeVerdict.model_validate_json((resp.text or "").strip())
        except Exception:
            time.sleep(min(8.0, 1.5 * (2 ** attempt)))
    return JudgeVerdict(
        evidence_grounded=(audit["det_verdict"] != "FAIL"),
        reasoning_sound=(audit["det_verdict"] != "FAIL"),
        creative_and_ab_aligned=True,
        verdict=audit["det_verdict"],
        notes="LLM judge unavailable; fell back to deterministic audit.",
    )


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    load_dotenv(CODE_DIR / ".env")

    parser = argparse.ArgumentParser(description="Evaluate generated output.csv and agent traces.")
    parser.add_argument("--input", type=Path, default=REPO_ROOT / "dataset" / "marketing_requests.csv")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "output.csv")
    parser.add_argument("--trace-dir", type=Path, default=CODE_DIR / "traces")
    parser.add_argument("--gold", type=Path, default=None, help="Optional gold CSV (e.g. dataset/sample_output.csv).")
    parser.add_argument("--report", type=Path, default=EVAL_DIR / "evaluation.md")
    parser.add_argument("--skip-llm-judge", action="store_true", help="Run deterministic checks only.")
    parser.add_argument("--judge-model", type=str, default=None)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8") as fh:
        requests_list = list(csv.DictReader(fh))
    with args.output.open("r", encoding="utf-8") as fh:
        preds_by_id = {r["case_id"]: r for r in csv.DictReader(fh)}

    gold_by_id: dict[str, dict[str, str]] = {}
    if args.gold and args.gold.exists():
        with args.gold.open("r", encoding="utf-8") as fh:
            gold_by_id = {r["case_id"]: r for r in csv.DictReader(fh)}

    auditor = GroundTruthAuditor(REPO_ROOT / "dataset")
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    judge_model = args.judge_model or os.getenv("GEMINI_EVAL_MODEL", "gemini-2.5-flash")
    client = genai.Client(api_key=api_key) if (api_key and not args.skip_llm_judge) else None

    results: list[dict[str, Any]] = []

    def eval_one(req: dict[str, str]) -> dict[str, Any]:
        cid = req["case_id"]
        pred_row = preds_by_id.get(cid)
        if pred_row is None:
            return {
                "case_id": cid,
                "final_verdict": "FAIL",
                "det_verdict": "FAIL",
                "errors": [f"Missing prediction row for {cid} in {args.output.name}."],
                "warnings": [],
                "tools_called": [],
                "gold_match": None,
                "judge": None,
            }
        trace_path = args.trace_dir / f"{cid}.json"
        trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else None
        audit = auditor.audit_case(req, pred_row, trace, gold_by_id.get(cid))
        judge: Optional[JudgeVerdict] = None
        if client is not None:
            judge = run_llm_judge(client, judge_model, req, pred_row, audit)

        if audit["det_verdict"] == "FAIL" or (judge and judge.verdict == "FAIL"):
            final_verdict = "FAIL"
        elif audit["det_verdict"] == "WARN" or (judge and judge.verdict == "WARN"):
            final_verdict = "WARN"
        else:
            final_verdict = "PASS"

        return {
            "case_id": cid,
            "final_verdict": final_verdict,
            "det_verdict": audit["det_verdict"],
            "errors": audit["errors"],
            "warnings": audit["warnings"],
            "tools_called": audit.get("tools_called", []),
            "gold_match": audit.get("gold_match"),
            "judge": judge.model_dump() if judge else None,
        }

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(eval_one, req) for req in requests_list]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Evaluating cases"):
            results.append(fut.result())

    order = {r["case_id"]: idx for idx, r in enumerate(requests_list)}
    results.sort(key=lambda x: order[x["case_id"]])

    n_total = len(results)
    n_pass = sum(1 for r in results if r["final_verdict"] == "PASS")
    n_warn = sum(1 for r in results if r["final_verdict"] == "WARN")
    n_fail = sum(1 for r in results if r["final_verdict"] == "FAIL")

    lines = [
        "# Agent Evaluation Report",
        "",
        f"- **Input Requests**: `{args.input.name}` ({n_total} cases)",
        f"- **Evaluated Output**: `{args.output.name}`",
        f"- **LLM Judge**: `{judge_model}`" if client else "- **LLM Judge**: disabled (`--skip-llm-judge` or no API key)",
        f"- **PASS**: {n_pass} | **WARN**: {n_warn} | **FAIL**: {n_fail}",
    ]

    if gold_by_id:
        g_alloc = sum(1 for r in results if (r.get("gold_match") or {}).get("exact_alloc"))
        g_unalloc = sum(1 for r in results if (r.get("gold_match") or {}).get("exact_unalloc"))
        lines.append(f"- **Gold Sample Allocation Exact Match**: {g_alloc}/{n_total} | **Unallocated Match**: {g_unalloc}/{n_total}")

    lines.extend([
        "",
        "## Per-Case Verdicts",
        "",
        "| Case ID | Verdict | Deterministic | Tools Used | Reason & Findings |",
        "| --- | --- | --- | --- | --- |",
    ])
    for r in results:
        tools_str = ", ".join(r["tools_called"]) if r["tools_called"] else "none"
        notes_parts = []
        if r["errors"]:
            notes_parts.append("Errors: " + "; ".join(r["errors"]))
        if r["warnings"]:
            notes_parts.append("Warnings: " + "; ".join(r["warnings"]))
        if r["judge"] and r["judge"].get("notes"):
            notes_parts.append("Judge: " + r["judge"]["notes"])
        if not notes_parts:
            notes_parts.append("All evidence, reasoning, and decision constraint checks passed.")
        reason_clean = " | ".join(notes_parts).replace("\n", " ").replace("|", "/")
        lines.append(f"| `{r['case_id']}` | **{r['final_verdict']}** | {r['det_verdict']} | `{tools_str}` | {reason_clean} |")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Evaluation complete: PASS={n_pass}, WARN={n_warn}, FAIL={n_fail} -> {args.report}")


if __name__ == "__main__":
    main()
