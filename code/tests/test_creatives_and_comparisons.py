"""Tests for Phase 6 (Creative Analysis / VLM) and Phase 7 (Campaign Comparison Engine)."""

from __future__ import annotations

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

from comparison_engine import (
    analyze_ab_comparison,
    check_scope_comparability,
    evaluate_proposed_test_feasibility,
)
from data_tools import MarketingDataToolkit
from vlm_inspector import VLMCreativeInspector


class _MockModels:
    def __init__(self) -> None:
        self.calls = 0

    def generate_content(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            text="Observed 1 cup of Da Hong Pao oolong drink on a light table.",
            usage_metadata=SimpleNamespace(
                prompt_token_count=100,
                candidates_token_count=20,
                cached_content_token_count=0,
                thoughts_token_count=0,
                total_token_count=120,
            ),
        )


class _MockGenAIClient:
    def __init__(self) -> None:
        self.models = _MockModels()


class TestCreativeAndComparisonEngine(unittest.TestCase):
    def test_vlm_inspector_handles_text_missing_and_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mock_client = _MockGenAIClient()
            vlm = VLMCreativeInspector(
                dataset_dir=DATASET_DIR,
                cache_path=Path(tmp) / "vlm_cache.json",
                client=mock_client,
            )
            # Text-only ad
            txt = vlm.inspect_media("ad_12", "")
            self.assertEqual(txt["media_type"], "text_only")
            self.assertEqual(mock_client.models.calls, 0)

            # Missing file
            missing = vlm.inspect_media("ad_999", "media/does_not_exist.jpg")
            self.assertIn("error", missing)

            # Real image in dataset + cache verification
            tk = MarketingDataToolkit(dataset_dir=DATASET_DIR, vlm_inspector=vlm)
            res1 = tk.inspect_ad_media("ad_28", focus_question="Count phones shown.")
            self.assertEqual(res1["media_type"], "image")
            self.assertFalse(res1["cached"])
            self.assertEqual(mock_client.models.calls, 1)

            res2 = tk.inspect_ad_media("ad_28", focus_question="Count phones shown.")
            self.assertTrue(res2["cached"])
            self.assertEqual(mock_client.models.calls, 1)

    def test_ab_comparison_validity_and_pending_protection(self) -> None:
        tk = MarketingDataToolkit(dataset_dir=DATASET_DIR)
        ab = tk.get_ab_tests(
            case_id="case_01",
            campaign_id="campaign_03",
            as_of="2026-06-05",
            objective="cost_per_outcome",
            success_event="first_fulfilled_attributed_app_order",
            secondary_metric="seven_day_uninstall_rate",
            secondary_operator="<=",
            secondary_limit_pct=10.0,
        )
        comp_01 = next(c for c in ab["comparisons"] if c["comparison_id"] == "ab-test_01")
        self.assertTrue(comp_01["validity_analysis"]["sufficient_evidence"])
        self.assertTrue(comp_01["validity_analysis"]["spend_parity"])
        self.assertEqual(comp_01["validity_analysis"]["winner_arm_id"], "arm_02")

        # Pending arm must refuse to declare a winner
        pending_comp = {
            "comparison_id": "ab-test_pending",
            "arms": [
                {
                    "arm_id": "arm_01",
                    "pooled_spend_usd": 50.0,
                    "pooled_success_event_count": 10,
                    "pooled_cost_per_outcome": 5.0,
                    "pooled_secondary_pct": 4.0,
                    "pooled_secondary_meets_limit": True,
                    "changed_element": "control",
                    "held_fixed": "same",
                    "secondary_reports": [{"window_days": 7}],
                },
                {
                    "arm_id": "arm_02",
                    "pooled_spend_usd": 50.0,
                    "pooled_success_event_count": None,
                    "pooled_cost_per_outcome": None,
                    "pooled_secondary_pct": None,
                    "pooled_secondary_meets_limit": None,
                    "changed_element": "variant",
                    "held_fixed": "same",
                    "secondary_reports": [{"window_days": 7}],
                },
            ],
        }
        v = analyze_ab_comparison(pending_comp, objective="cost_per_outcome")
        self.assertFalse(v["sufficient_evidence"])
        self.assertIsNone(v["winner_arm_id"])

    def test_scope_comparability_and_proposed_test_feasibility(self) -> None:
        comp = check_scope_comparability(
            {"audience": "runners", "platform": "Facebook", "channel": "facebook_feed", "language": "en-US"},
            {"audience": "runners", "platform": "Facebook", "channel": "facebook_feed", "language": "es-ES"},
        )
        self.assertTrue(comp["audience_compatible"])
        self.assertFalse(comp["language_compatible"])

        feas = evaluate_proposed_test_feasibility(
            arm_cost_usd=25.0,
            num_arms=2,
            one_time_fee_usd=10.0,
            available_for_test_usd=55.0,
            as_of="2026-11-20",
            test_needed_by="2026-11-28",
            delivery_days=3,
            reporting_wait_days=4,
        )
        self.assertEqual(feas["estimated_cost_usd"], 60.0)
        self.assertFalse(feas["fits_budget"])
        self.assertEqual(feas["earliest_settle_date"], "2026-11-27")
        self.assertTrue(feas["fits_deadline"])


if __name__ == "__main__":
    unittest.main()
