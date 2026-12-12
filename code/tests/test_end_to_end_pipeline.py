"""Tests for Phase 13-17: End-to-End Pipeline, Submission Packaging, and Credential-Gated Live Test."""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignPlannerAgent
from budget_optimizer import optimize_budget_allocation
from data_tools import MarketingDataToolkit
from evaluation.main import GroundTruthAuditor
from main import plan_to_csv_row, write_output_csv
from package_submission import build_chat_transcript_zip, build_code_zip
from usage_tracker import UsageTracker
from validator import validate_output_csv


class _DeterministicMockModels:
    """Mock Gemini client that invokes real toolkit tools & deterministic optimizer per request."""

    def __init__(self, toolkit: MarketingDataToolkit) -> None:
        self.toolkit = toolkit
        self._stage: dict[str, int] = {}

    def generate_content(self, **kwargs):
        contents = kwargs["contents"]
        # Identify case_id from initial user prompt
        first_text = contents[0].parts[0].text
        req_start = first_text.find('"case_id": "') + len('"case_id": "')
        case_id = first_text[req_start : first_text.find('"', req_start)]
        step = self._stage.get(case_id, 0) + 1
        self._stage[case_id] = step

        usage = SimpleNamespace(
            prompt_token_count=150,
            candidates_token_count=40,
            cached_content_token_count=0,
            thoughts_token_count=0,
            total_token_count=190,
        )

        # Extract request details from prompt JSON
        json_block = first_text.split("Parsed Request Context:\n", 1)[1].split("\n\nInstructions:", 1)[0]
        ctx = json.loads(json_block)

        if step == 1:
            calls = [
                SimpleNamespace(name="get_campaign_brief", args={"campaign_id": ctx["campaign_id"]}),
                SimpleNamespace(
                    name="get_performance_by_scope",
                    args={
                        "case_id": ctx["case_id"],
                        "as_of": ctx["as_of"],
                        "objective": ctx["objective"],
                        "success_event": ctx["success_event"],
                        "secondary_metric": ctx["secondary_constraint"]["metric"],
                        "secondary_operator": ctx["secondary_constraint"]["operator"],
                        "secondary_limit_pct": ctx["secondary_constraint"]["limit_pct"],
                        "outcome_value_usd": ctx.get("outcome_value_usd"),
                        "incentive_cost_usd": ctx.get("incentive_cost_usd"),
                    },
                ),
            ]
            if ctx.get("requires_ab_analysis_or_proposal"):
                calls.append(
                    SimpleNamespace(
                        name="get_ab_tests",
                        args={
                            "case_id": ctx["case_id"],
                            "campaign_id": ctx["campaign_id"],
                            "as_of": ctx["as_of"],
                        },
                    )
                )
            if ctx.get("requires_creative_inspection"):
                calls.append(
                    SimpleNamespace(
                        name="get_video_segments",
                        args={"ad_id_or_delivery_id": "ad_13", "as_of": ctx["as_of"]},
                    )
                )
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=None)],
                function_calls=calls,
                text="",
                usage_metadata=usage,
            )

        if step == 2:
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=None)],
                function_calls=[],
                text="Analysis complete.",
                usage_metadata=usage,
            )

        # Final structured synthesis using deterministic optimizer
        perf = self.toolkit.get_performance_by_scope(
            case_id=ctx["case_id"],
            as_of=ctx["as_of"],
            objective=ctx["objective"],
            success_event=ctx["success_event"],
            secondary_metric=ctx["secondary_constraint"]["metric"],
            secondary_operator=ctx["secondary_constraint"]["operator"],
            secondary_limit_pct=ctx["secondary_constraint"]["limit_pct"],
            outcome_value_usd=ctx.get("outcome_value_usd"),
            incentive_cost_usd=ctx.get("incentive_cost_usd"),
        )
        opt = optimize_budget_allocation(
            budget_usd=ctx["budget_usd"],
            objective=ctx["objective"],
            candidates=perf["candidates"],
            scopes_summary=perf["scopes_summary"],
        )
        dm_items = [
            {
                "ad_variant_id": c["ad_id"],
                "scope": {"scope_id": c["scope_id"]},
                "spend_usd": c["pooled_spend_usd"],
                "qualifying_outcomes": c["qualifying_outcomes"],
                "primary": c["primary"],
                "secondary": {
                    "name": c["secondary"]["name"],
                    "value": c["secondary"]["value"],
                    "unit": c["secondary"]["unit"],
                    "status": c["secondary"]["status"],
                    "operator": c["secondary"]["operator"],
                    "limit": c["secondary"]["limit"],
                    "meets_limit": c["secondary"]["meets_limit"],
                },
            }
            for c in perf["candidates"]
        ]
        payload = {
            "allocations_json": opt["allocations"],
            "unallocated_budget_usd": opt["unallocated_budget_usd"],
            "decision_metrics_json": dm_items,
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": ctx["case_id"], "detail": "Request parameters and cutoff"}],
            "rationale": f"Optimized {ctx['objective']} under budget ${ctx['budget_usd']}.",
        }
        return SimpleNamespace(
            candidates=[SimpleNamespace(content=None)],
            function_calls=[],
            text=json.dumps(payload),
            usage_metadata=usage,
        )


class _DeterministicMockClient:
    def __init__(self, toolkit: MarketingDataToolkit) -> None:
        self.models = _DeterministicMockModels(toolkit)


def test_end_to_end_pipeline_on_sample_subset_and_packaging() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        sample_in = tmp_dir / "mini_requests.csv"
        sample_out = tmp_dir / "mini_output.csv"
        trace_dir = tmp_dir / "traces"

        # Take first 5 sample requests
        with (DATASET_DIR / "sample_marketing_requests.csv").open("r", encoding="utf-8") as fh:
            all_rows = list(csv.DictReader(fh))
            fieldnames = list(all_rows[0].keys())
        mini_rows = all_rows[:5]
        with sample_in.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
            w.writeheader()
            w.writerows(mini_rows)

        tk = MarketingDataToolkit(DATASET_DIR)
        tracker = UsageTracker()
        tracker.set_requests_count(len(mini_rows))
        agent = CampaignPlannerAgent(toolkit=tk, client=_DeterministicMockClient(tk), usage_tracker=tracker)

        rows_by_id = {}
        for req in mini_rows:
            res = agent.run_case(req, trace_dir=trace_dir)
            rows_by_id[req["case_id"]] = plan_to_csv_row(req["case_id"], res["plan"])

        write_output_csv(rows_by_id, [r["case_id"] for r in mini_rows], sample_out)
        val_res = validate_output_csv(sample_in, sample_out, DATASET_DIR)
        assert val_res["valid"], val_res["errors"]
        assert val_res["total_rows"] == 5

        # Audit via independent evaluator
        auditor = GroundTruthAuditor(DATASET_DIR)
        with sample_out.open("r", encoding="utf-8") as fh:
            out_map = {r["case_id"]: r for r in csv.DictReader(fh)}
        for req in mini_rows:
            cid = req["case_id"]
            tr = json.loads((trace_dir / f"{cid}.json").read_text(encoding="utf-8"))
            audit = auditor.audit_case(req, out_map[cid], tr)
            assert audit["det_verdict"] == "PASS", f"{cid}: {audit['errors']} {audit['warnings']}"

        # Usage markdown
        usage_md = tracker.render_markdown_report()
        assert "Requests Processed**: 5" in usage_md

        # Test submission archive packager (Phase 17)
        code_zip = tmp_dir / "code.zip"
        code_pkg = build_code_zip(CODE_DIR, code_zip)
        assert code_pkg["integrity_ok"]
        assert "main.py" in code_pkg["members"]
        assert "evaluation/main.py" in code_pkg["members"]
        assert not any("__pycache__" in m for m in code_pkg["members"])
        assert not any(m.endswith(".env") for m in code_pkg["members"])

        chat_zip = tmp_dir / "chat_transcript.zip"
        chat_pkg = build_chat_transcript_zip(REPO_ROOT / "log.txt", None, chat_zip)
        assert chat_pkg["integrity_ok"]
        assert chat_pkg["members"] == ["log.txt"]


@pytest.mark.skipif(
    not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
    reason="GEMINI_API_KEY / GOOGLE_API_KEY is not configured in environment.",
)
def test_live_gemini_single_case_integration() -> None:
    from google import genai
    from vlm_inspector import VLMCreativeInspector

    with (DATASET_DIR / "sample_marketing_requests.csv").open("r", encoding="utf-8") as fh:
        req = next(csv.DictReader(fh))

    with tempfile.TemporaryDirectory() as tmp:
        client = genai.Client()
        tracker = UsageTracker()
        vlm = VLMCreativeInspector(DATASET_DIR, Path(tmp) / "vlm.json", client=client, usage_tracker=tracker)
        tk = MarketingDataToolkit(DATASET_DIR, vlm_inspector=vlm)
        agent = CampaignPlannerAgent(tk, client=client, usage_tracker=tracker)
        res = agent.run_case(req, trace_dir=Path(tmp) / "traces")
        assert res["trace"]["verification"]["valid"]
