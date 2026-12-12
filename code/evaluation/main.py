"""Independent whole-agent evaluator (Phase 12): Evidence, Comparison Reasoning, and Decision Quality."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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

from agent import RateLimiter
from validator import IndependentPlanValidator, validate_output_csv


class JudgeVerdict(BaseModel):
    evidence_grounded: bool
    comparison_reasoning_sound: bool
    decision_quality_sound: bool
    verdict: Literal["PASS", "WARN", "FAIL"]
    notes: str = Field(description="Concise 1-2 sentence explanation of the evaluation verdict.")


class GroundTruthAuditor:
    """Evaluates evidence retrieval, comparison reasoning, and decision quality independently of the agent."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir
        self.validator = IndependentPlanValidator(dataset_dir=dataset_dir)

    def audit_case(
        self,
        req: dict[str, str],
        pred_row: dict[str, str],
        trace: Optional[dict[str, Any]],
        gold_row: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
        case_id = req["case_id"]
        val_res = self.validator.validate_row(req, pred_row)

        ev_errors = list(val_res["evidence_errors"])
        ev_warnings = list(val_res["evidence_warnings"])
        cp_errors = list(val_res["comparison_errors"])
        cp_warnings = list(val_res["comparison_warnings"])
        dc_errors = list(val_res["decision_errors"])
        dc_warnings = list(val_res["decision_warnings"])

        # Trace-level Evidence Retrieval checks (independent of agent's internal rationale)
        tools_called = set((trace or {}).get("tools_called") or [])
        if trace is None:
            ev_warnings.append("No agent trace file found.")
        else:
            has_bundle = "get_case_evidence_bundle" in tools_called
            if not has_bundle and "get_campaign_brief" not in tools_called:
                ev_warnings.append("Trace missing get_campaign_brief call.")
            if not has_bundle and "get_performance_by_scope" not in tools_called:
                ev_errors.append("Trace missing get_performance_by_scope call.")
            q_lower = req["question"].lower()
            if any(w in q_lower for w in ("video", "image", "opening", "frame", "shot", "cup", "still")):
                if not has_bundle and "inspect_ad_media" not in tools_called and "get_video_segments" not in tools_called:
                    ev_warnings.append("Visual/video question answered without inspect_ad_media or get_video_segments.")
            if any(w in q_lower for w in ("a/b", "comparison", "ab test", "follow-up")) and not has_bundle and "get_ab_tests" not in tools_called:
                cp_warnings.append("A/B question answered without get_ab_tests call.")

        # Optional comparison against gold sample (never used for scored cases)
        gold_match: Optional[dict[str, Any]] = None
        if gold_row is not None:
            try:
                gold_allocs = {
                    (a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"])
                    for a in json.loads(gold_row["allocations_json"])
                }
                pred_allocs = {
                    (a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"])
                    for a in json.loads(pred_row["allocations_json"])
                }
                exact_alloc = gold_allocs == pred_allocs
                exact_unalloc = abs(float(pred_row["unallocated_budget_usd"]) - float(gold_row["unallocated_budget_usd"])) <= 1e-3
                if not exact_alloc:
                    dc_warnings.append(f"Allocation differs from gold sample: pred={pred_allocs} vs gold={gold_allocs}.")
                gold_match = {"exact_alloc": exact_alloc, "exact_unalloc": exact_unalloc}
            except Exception:
                gold_match = {"exact_alloc": False, "exact_unalloc": False}

        ev_v = "FAIL" if ev_errors else ("WARN" if ev_warnings else "PASS")
        cp_v = "FAIL" if cp_errors else ("WARN" if cp_warnings else "PASS")
        dc_v = "FAIL" if dc_errors else ("WARN" if dc_warnings else "PASS")

        all_errors = ev_errors + cp_errors + dc_errors
        all_warnings = ev_warnings + cp_warnings + dc_warnings
        det_verdict = "FAIL" if all_errors else ("WARN" if all_warnings else "PASS")

        perf_summary = [
            {"scope_id": sid, "ad_id": aid, **pdata}
            for (sid, aid), pdata in sorted(val_res.get("perf_summary", {}).items())
        ]

        return {
            "case_id": case_id,
            "det_verdict": det_verdict,
            "evidence_verdict": ev_v,
            "comparison_verdict": cp_v,
            "decision_verdict": dc_v,
            "errors": all_errors,
            "warnings": all_warnings,
            "tools_called": sorted(tools_called),
            "gold_match": gold_match,
            "perf_summary": perf_summary,
        }


def run_llm_judge(
    client: genai.Client,
    model: str,
    req: dict[str, str],
    pred_row: dict[str, str],
    audit: dict[str, Any],
    rate_limiter: Optional[RateLimiter] = None,
) -> JudgeVerdict:
    prompt = (
        "You are an independent marketing-analytics evaluator auditing an agent's campaign plan.\n"
        f"Request:\n{json.dumps(req, indent=2, ensure_ascii=False)}\n\n"
        f"Independent SQLite Ground Truth Summary (at as_of={req['as_of']}):\n"
        f"{json.dumps(audit.get('perf_summary', []), indent=2, ensure_ascii=False)}\n\n"
        f"Deterministic Audit Result:\n"
        f"{json.dumps({'det_verdict': audit['det_verdict'], 'errors': audit['errors'], 'warnings': audit['warnings']}, indent=2)}\n\n"
        f"Agent Output Row:\n{json.dumps(pred_row, indent=2, ensure_ascii=False)}\n\n"
        "Assess all three dimensions strictly:\n"
        "1. `evidence_grounded`: Retrieved valid evidence <= as_of without fabricating numbers.\n"
        "2. `comparison_reasoning_sound`: Alternatives, measurement windows, audiences, and A/B comparisons/proposals are fairly and accurately analyzed.\n"
        "3. `decision_quality_sound`: Allocations, unallocated budget, limits, and rationale align with the client's objective and question.\n"
        "Set `verdict` to PASS, WARN, or FAIL (always FAIL if deterministic errors exist)."
    )
    for attempt in range(6):
        try:
            if rate_limiter is not None:
                rate_limiter.wait()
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
        except Exception as exc:
            status_code = getattr(exc, "code", None)
            err_str = str(exc)
            if status_code in (400, 401, 403, 404) or "API_KEY_INVALID" in err_str or "GenerateRequestsPerDay" in err_str:
                break
            delay_m = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+)", err_str)
            sleep_s = float(delay_m.group(1)) + 2.0 if delay_m else min(30.0, 2.0 * (2 ** attempt))
            time.sleep(min(65.0, sleep_s))
    return JudgeVerdict(
        evidence_grounded=(audit["evidence_verdict"] != "FAIL"),
        comparison_reasoning_sound=(audit["comparison_verdict"] != "FAIL"),
        decision_quality_sound=(audit["decision_verdict"] != "FAIL"),
        verdict=audit["det_verdict"],
        notes="LLM judge unavailable; fell back to independent deterministic audit.",
    )


def main() -> None:
    _placeholders = {"", "your_gemini_api_key_here", "your_key_here", "PASTE_YOUR_REAL_GEMINI_API_KEY"}
    if (os.getenv("GEMINI_API_KEY") or "").strip() in _placeholders:
        load_dotenv(REPO_ROOT / ".env", override=True)
        load_dotenv(CODE_DIR / ".env", override=True)
    else:
        load_dotenv(REPO_ROOT / ".env")
        load_dotenv(CODE_DIR / ".env")

    parser = argparse.ArgumentParser(description="Independent evaluator for generated output.csv and agent traces.")
    parser.add_argument("--input", type=Path, default=REPO_ROOT / "dataset" / "marketing_requests.csv")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "output.csv")
    parser.add_argument("--trace-dir", type=Path, default=CODE_DIR / "traces")
    parser.add_argument("--gold", type=Path, default=None, help="Optional gold CSV (e.g. dataset/sample_output.csv).")
    parser.add_argument("--report", type=Path, default=EVAL_DIR / "evaluation.md")
    parser.add_argument("--skip-llm-judge", action="store_true", help="Run deterministic checks only.")
    parser.add_argument("--judge-model", type=str, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rpm", type=float, default=12.0)
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8") as fh:
        requests_list = list(csv.DictReader(fh))
    preds_by_id: dict[str, dict[str, str]] = {}
    if args.output.exists():
        with args.output.open("r", encoding="utf-8") as fh:
            preds_by_id = {r["case_id"]: r for r in csv.DictReader(fh)}

    csv_validation = validate_output_csv(args.input, args.output, REPO_ROOT / "dataset")

    gold_by_id: dict[str, dict[str, str]] = {}
    if args.gold and args.gold.exists():
        with args.gold.open("r", encoding="utf-8") as fh:
            gold_by_id = {r["case_id"]: r for r in csv.DictReader(fh)}

    auditor = GroundTruthAuditor(REPO_ROOT / "dataset")
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    judge_model = args.judge_model or os.getenv("GEMINI_EVAL_MODEL", "gemini-3.5-flash-lite")
    client = genai.Client(api_key=api_key) if (api_key and not args.skip_llm_judge) else None
    rate_limiter = RateLimiter(args.rpm) if client is not None else None

    results: list[dict[str, Any]] = []

    def eval_one(req: dict[str, str]) -> dict[str, Any]:
        cid = req["case_id"]
        pred_row = preds_by_id.get(cid)
        if pred_row is None:
            return {
                "case_id": cid,
                "final_verdict": "FAIL",
                "det_verdict": "FAIL",
                "evidence_verdict": "FAIL",
                "comparison_verdict": "FAIL",
                "decision_verdict": "FAIL",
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
            judge = run_llm_judge(client, judge_model, req, pred_row, audit, rate_limiter=rate_limiter)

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
            "evidence_verdict": audit["evidence_verdict"],
            "comparison_verdict": audit["comparison_verdict"],
            "decision_verdict": audit["decision_verdict"],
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

    ev_pass = sum(1 for r in results if r["evidence_verdict"] == "PASS")
    cp_pass = sum(1 for r in results if r["comparison_verdict"] == "PASS")
    dc_pass = sum(1 for r in results if r["decision_verdict"] == "PASS")

    lines = [
        "# Independent Agent Evaluation Report",
        "",
        "## Evaluation Architecture & Methodology",
        "",
        "This report is generated by `code/evaluation/main.py` using `IndependentPlanValidator` (`code/validator.py`), which queries SQLite databases directly and operates independently from the planning agent.",
        "",
        "- **A. Evidence Retrieval**: Verifies trace tool coverage, `evidence_refs_json` source ID existence, and strict `reported_on <= as_of` / `effective_on <= as_of` temporal cutoffs.",
        "- **B. Comparison Reasoning**: Verifies primary/secondary metric math, status consistency (`confirmed` vs `pending` vs `unavailable`), `ab_tests` comparison IDs, and proposed test budget feasibility.",
        "- **C. Decision Quality**: Verifies `case_scopes` eligibility, campaign ad ownership, `scope_max_spend_usd`, active `ad_limits`, secondary limit compliance, and `allocated + unallocated == budget_usd`.",
        "",
        "## Aggregate Results",
        "",
        f"- **Input Requests**: `{args.input.name}` ({n_total} cases)",
        f"- **Evaluated Output**: `{args.output.name}` (CSV valid={csv_validation['valid']})",
        f"- **LLM Judge**: `{judge_model}`" if client else "- **LLM Judge**: disabled (`--skip-llm-judge` or missing `GEMINI_API_KEY`)",
        f"- **Overall Verdicts**: **PASS**={n_pass} | **WARN**={n_warn} | **FAIL**={n_fail}",
        f"- **Category PASS Counts**: Evidence={ev_pass}/{n_total} | Comparison Reasoning={cp_pass}/{n_total} | Decision Quality={dc_pass}/{n_total}",
    ]

    if gold_by_id:
        g_alloc = sum(1 for r in results if (r.get("gold_match") or {}).get("exact_alloc"))
        g_unalloc = sum(1 for r in results if (r.get("gold_match") or {}).get("exact_unalloc"))
        lines.append(f"- **Gold Sample Allocation Exact Match**: {g_alloc}/{n_total} | **Unallocated Match**: {g_unalloc}/{n_total}")

    lines.extend([
        "",
        "## Per-Case Verdicts",
        "",
        "| Case ID | Overall | Evidence | Comparison | Decision | Tools Used | Reason & Findings |",
        "| --- | --- | --- | --- | --- | --- | --- |",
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
            notes_parts.append("All evidence, comparison, and decision checks passed.")
        reason_clean = " | ".join(notes_parts).replace("\n", " ").replace("|", "/")
        lines.append(
            f"| `{r['case_id']}` | **{r['final_verdict']}** | {r['evidence_verdict']} | {r['comparison_verdict']} | {r['decision_verdict']} | `{tools_str}` | {reason_clean} |"
        )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Evaluation complete: PASS={n_pass}, WARN={n_warn}, FAIL={n_fail} -> {args.report}")


if __name__ == "__main__":
    main()
