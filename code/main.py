"""CLI entry point for running the HackerRank Orchestrate campaign planning agent."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from tqdm import tqdm

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignPlannerAgent, RateLimiter
from data_tools import MarketingDataToolkit
from request_parser import load_marketing_requests
from schemas import CampaignPlanOutput
from usage_tracker import UsageTracker
from validator import validate_output_csv
from vlm_inspector import VLMCreativeInspector


OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _setup_logging() -> None:
    log_dir = CODE_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "agent.log", encoding="utf-8"),
        ],
    )


def _compact_json(items: list[Any]) -> str:
    return json.dumps(items, separators=(",", ":"), ensure_ascii=False)


def _format_num(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return str(round(val, 2))


def plan_to_csv_row(case_id: str, plan: CampaignPlanOutput) -> dict[str, str]:
    d = plan.model_dump()
    return {
        "case_id": case_id,
        "allocations_json": _compact_json(d["allocations_json"]),
        "unallocated_budget_usd": _format_num(d["unallocated_budget_usd"]),
        "decision_metrics_json": _compact_json(d["decision_metrics_json"]),
        "creative_recommendations_json": _compact_json(d["creative_recommendations_json"]),
        "comparisons_json": _compact_json(d["comparisons_json"]),
        "evidence_refs_json": _compact_json(d["evidence_refs_json"]),
        "rationale": d["rationale"].replace("\r\n", " ").replace("\n", " ").strip(),
    }


def write_output_csv(rows_by_id: dict[str, dict[str, str]], ordered_ids: list[str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for cid in ordered_ids:
            if cid in rows_by_id:
                writer.writerow(rows_by_id[cid])


def main() -> None:
    _placeholders = {"", "your_gemini_api_key_here", "your_key_here", "PASTE_YOUR_REAL_GEMINI_API_KEY"}
    if (os.getenv("GEMINI_API_KEY") or "").strip() in _placeholders:
        load_dotenv(REPO_ROOT / ".env", override=True)
        load_dotenv(CODE_DIR / ".env", override=True)
    else:
        load_dotenv(REPO_ROOT / ".env")
        load_dotenv(CODE_DIR / ".env")
    _setup_logging()

    parser = argparse.ArgumentParser(description="Run the campaign planning agent on marketing requests.")
    parser.add_argument(
        "--input",
        type=Path,
        default=REPO_ROOT / "dataset" / "marketing_requests.csv",
        help="Input requests CSV path (default: dataset/marketing_requests.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "output.csv",
        help="Output CSV path (default: output.csv at repository root).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of requests to run.")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent worker threads (default: 4).")
    parser.add_argument("--rpm", type=float, default=12.0, help="Max Gemini API requests/min across workers (0 = unlimited).")
    parser.add_argument("--model", type=str, default=None, help="Override GEMINI_AGENT_MODEL.")
    parser.add_argument("--vlm-model", type=str, default=None, help="Override GEMINI_VLM_MODEL.")
    parser.add_argument("--resume", action="store_true", help="Skip case_ids already present in trace_dir.")
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=CODE_DIR / "traces",
        help="Directory to store per-case JSON agent traces.",
    )
    args = parser.parse_args()

    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key or api_key in _placeholders:
        print(
            "ERROR: GEMINI_API_KEY (or GOOGLE_API_KEY) is missing or still set to a placeholder. "
            "Replace it with a valid Gemini API key from https://aistudio.google.com/apikey in your environment or .env file.",
            file=sys.stderr,
        )
        sys.exit(1)

    parsed_requests = load_marketing_requests(args.input)
    if args.limit is not None:
        parsed_requests = parsed_requests[: args.limit]

    requests_list = [
        {
            "case_id": r.case_id,
            "campaign_id": r.campaign_id,
            "question": r.question,
            "as_of": r.as_of,
            "decision_deadline": r.decision_deadline or "",
            "budget_usd": str(r.budget_usd),
            "objective": r.objective,
            "success_event": r.success_event,
            "outcome_value_usd": "" if r.outcome_value_usd is None else str(r.outcome_value_usd),
            "incentive_cost_usd": "" if r.incentive_cost_usd is None else str(r.incentive_cost_usd),
            "secondary_metric": r.secondary_metric,
            "secondary_operator": r.secondary_operator,
            "secondary_limit_pct": str(r.secondary_limit_pct),
        }
        for r in parsed_requests
    ]

    ordered_ids = [r["case_id"] for r in requests_list]
    usage_tracker = UsageTracker()
    usage_json_path = CODE_DIR / "evaluation" / "usage_stats.json"
    if args.resume and usage_json_path.exists():
        usage_tracker.load_and_merge_json(usage_json_path)
    usage_tracker.set_requests_count(len(requests_list))

    client = genai.Client(api_key=api_key)
    vlm = VLMCreativeInspector(
        dataset_dir=REPO_ROOT / "dataset",
        cache_path=CODE_DIR / "cache" / "vlm_cache.json",
        model=args.vlm_model,
        client=client,
        usage_tracker=usage_tracker,
    )
    toolkit = MarketingDataToolkit(dataset_dir=REPO_ROOT / "dataset", vlm_inspector=vlm)
    validation = toolkit.validate_data_sources()
    if not validation["valid"]:
        raise RuntimeError(f"Dataset validation failed: {validation['issues']}")

    agent = CampaignPlannerAgent(
        toolkit=toolkit,
        model=args.model,
        client=client,
        usage_tracker=usage_tracker,
        rate_limiter=RateLimiter(args.rpm),
    )

    rows_by_id: dict[str, dict[str, str]] = {}
    pending_requests: list[dict[str, str]] = []

    for req in requests_list:
        cid = req["case_id"]
        trace_file = args.trace_dir / f"{cid}.json"
        if args.resume and trace_file.exists():
            try:
                saved = json.loads(trace_file.read_text(encoding="utf-8"))
                plan = CampaignPlanOutput.model_validate(saved["final_plan"])
                rows_by_id[cid] = plan_to_csv_row(cid, plan)
                continue
            except Exception:
                pass
        pending_requests.append(req)

    interrupted_err: Exception | None = None
    if pending_requests:
        try:
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                futures = {
                    pool.submit(agent.run_case, req, args.trace_dir): req["case_id"]
                    for req in pending_requests
                }
                for fut in tqdm(as_completed(futures), total=len(futures), desc="Planning campaigns"):
                    cid = futures[fut]
                    try:
                        res = fut.result()
                        rows_by_id[cid] = plan_to_csv_row(cid, res["plan"])
                    except Exception as exc:
                        interrupted_err = exc
                        for pending_fut in futures:
                            pending_fut.cancel()
                        break
        finally:
            usage_tracker.save_json(usage_json_path)
            (CODE_DIR / "evaluation" / "usage_report.md").write_text(
                usage_tracker.render_markdown_report(),
                encoding="utf-8",
            )

    if interrupted_err is not None:
        print(
            f"Stopped early after completing {len(rows_by_id)}/{len(ordered_ids)} cases due to error: {interrupted_err}",
            file=sys.stderr,
        )
        print("Re-run with --resume to continue from saved traces.", file=sys.stderr)
        sys.exit(1)

    write_output_csv(rows_by_id, ordered_ids, args.output)
    csv_check = validate_output_csv(args.input, args.output, REPO_ROOT / "dataset")
    print(f"Wrote {len(rows_by_id)} rows to {args.output} (valid={csv_check['valid']})")
    if not csv_check["valid"]:
        print(f"Validation errors: {csv_check['errors']}", file=sys.stderr)
    print(f"Updated usage stats at {CODE_DIR / 'evaluation' / 'usage_report.md'}")


if __name__ == "__main__":
    main()
