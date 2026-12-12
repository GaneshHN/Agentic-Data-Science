"""End-to-end tests for Phase 8 (Agent Workflow with mocked Gemini) and Evaluator (37 Gold Samples)."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignPlannerAgent
from data_tools import MarketingDataToolkit
from evaluation.main import GroundTruthAuditor
from usage_tracker import UsageTracker


class _MockAgentModels:
    def __init__(self) -> None:
        self.step = 0

    def generate_content(self, **kwargs):
        self.step += 1
        usage = SimpleNamespace(
            prompt_token_count=200,
            candidates_token_count=50,
            cached_content_token_count=0,
            thoughts_token_count=0,
            total_token_count=250,
        )
        # Turn 1: agent calls get_campaign_brief & get_performance_by_scope
        if self.step == 1:
            fc1 = SimpleNamespace(name="get_campaign_brief", args={"campaign_id": "campaign_03"})
            fc2 = SimpleNamespace(
                name="get_performance_by_scope",
                args={
                    "case_id": "case_01",
                    "as_of": "2026-06-05",
                    "objective": "cost_per_outcome",
                    "success_event": "first_fulfilled_attributed_app_order",
                    "secondary_metric": "seven_day_uninstall_rate",
                    "secondary_operator": "<=",
                    "secondary_limit_pct": 10.0,
                },
            )
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=None)],
                function_calls=[fc1, fc2],
                text="",
                usage_metadata=usage,
            )
        # Turn 2: agent concludes analysis
        if self.step == 2:
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=None)],
                function_calls=[],
                text="Ready to produce final JSON.",
                usage_metadata=usage,
            )
        # Turn 3 (synthesis attempt 1): deliberately violate budget cap to verify deterministic repair loop!
        if self.step == 3:
            bad_json = json.dumps({
                "allocations_json": [
                    {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 90}
                ],
                "unallocated_budget_usd": 90,
                "decision_metrics_json": [],
                "creative_recommendations_json": [],
                "comparisons_json": [],
                "evidence_refs_json": [{"source_id": "case_01", "detail": "Request context"}],
                "rationale": "Initial attempt exceeding ad_12 Boston cap of $55.",
            })
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=None)],
                function_calls=[],
                text=bad_json,
                usage_metadata=usage,
            )
        # Turn 4 (synthesis attempt 2): repaired valid allocation
        good_json = json.dumps({
            "allocations_json": [
                {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55},
                {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
            ],
            "unallocated_budget_usd": 15,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": "case_01", "detail": "Request context"}],
            "rationale": "Repaired valid plan respecting $55 Boston cap and $110 Seattle cap.",
        })
        return SimpleNamespace(
            candidates=[SimpleNamespace(content=None)],
            function_calls=[],
            text=good_json,
            usage_metadata=usage,
        )


class _MockAgentClient:
    def __init__(self) -> None:
        self.models = _MockAgentModels()


class TestAgentAndEvaluator(unittest.TestCase):
    def test_agent_tool_loop_and_constraint_repair(self) -> None:
        with (DATASET_DIR / "sample_marketing_requests.csv").open("r", encoding="utf-8") as fh:
            case_01 = next(csv.DictReader(fh))

        tracker = UsageTracker()
        tracker.set_requests_count(1)
        tk = MarketingDataToolkit(dataset_dir=DATASET_DIR)
        agent = CampaignPlannerAgent(
            toolkit=tk,
            client=_MockAgentClient(),
            usage_tracker=tracker,
        )

        with tempfile.TemporaryDirectory() as tmp:
            res = agent.run_case(case_01, trace_dir=Path(tmp))
            trace_file = Path(tmp) / "case_01.json"
            self.assertTrue(trace_file.exists())
            self.assertTrue(res["trace"]["verification"]["valid"])
            self.assertEqual(res["plan"].unallocated_budget_usd, 15.0)
            self.assertIn("get_campaign_brief", res["trace"]["tools_called"])
            self.assertIn("get_performance_by_scope", res["trace"]["tools_called"])
            self.assertEqual(tracker.to_dict()["breakdown"][0]["calls"], 4)

    def test_evaluator_passes_all_37_gold_samples(self) -> None:
        auditor = GroundTruthAuditor(DATASET_DIR)
        with (DATASET_DIR / "sample_marketing_requests.csv").open("r", encoding="utf-8") as fh:
            reqs = list(csv.DictReader(fh))
        with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8") as fh:
            golds = {r["case_id"]: r for r in csv.DictReader(fh)}

        for req in reqs:
            cid = req["case_id"]
            res = auditor.audit_case(
                req=req,
                pred_row=golds[cid],
                trace={
                    "tools_called": [
                        "get_campaign_brief",
                        "get_performance_by_scope",
                        "get_ab_tests",
                        "inspect_ad_media",
                        "get_video_segments",
                    ]
                },
                gold_row=golds[cid],
            )
            self.assertEqual(res["det_verdict"], "PASS", msg=f"{cid}: {res['errors']} {res['warnings']}")

    def test_evaluator_catches_temporal_leakage_and_constraint_violations(self) -> None:
        auditor = GroundTruthAuditor(DATASET_DIR)
        with (DATASET_DIR / "sample_marketing_requests.csv").open("r", encoding="utf-8") as fh:
            req = next(csv.DictReader(fh))
        with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8") as fh:
            gold = dict(next(csv.DictReader(fh)))

        # Inject a secondary-report from a future date (> 2026-06-05) and bad unallocated budget
        gold["unallocated_budget_usd"] = "999"
        refs = json.loads(gold["evidence_refs_json"])
        refs.append({"source_id": "secondary-report_05", "detail": "Future report leaked"})
        gold["evidence_refs_json"] = json.dumps(refs)

        res = auditor.audit_case(
            req=req,
            pred_row=gold,
            trace={"tools_called": ["get_campaign_brief", "get_performance_by_scope"]},
        )
        self.assertEqual(res["det_verdict"], "FAIL")
        self.assertEqual(res["evidence_verdict"], "FAIL")
        self.assertEqual(res["decision_verdict"], "FAIL")

    def test_agent_fails_fast_on_invalid_api_key_error(self) -> None:
        class _AuthFailModels:
            def __init__(self) -> None:
                self.calls = 0

            def generate_content(self, **kwargs):
                self.calls += 1
                err = RuntimeError("400 INVALID_ARGUMENT: API_KEY_INVALID")
                err.code = 400
                raise err

        class _AuthFailClient:
            def __init__(self) -> None:
                self.models = _AuthFailModels()

        with (DATASET_DIR / "sample_marketing_requests.csv").open("r", encoding="utf-8") as fh:
            case_01 = next(csv.DictReader(fh))
        client = _AuthFailClient()
        agent = CampaignPlannerAgent(toolkit=MarketingDataToolkit(DATASET_DIR), client=client)
        with self.assertRaises(RuntimeError):
            agent.run_case(case_01)
        self.assertEqual(client.models.calls, 1)


if __name__ == "__main__":
    unittest.main()
