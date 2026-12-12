"""Tests for Phase 4 (Evidence Retrieval) and Phase 5 (Performance Metric Calculations)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_tools import MarketingDataToolkit
from metrics import (
    compute_conversion_rate,
    compute_cpa,
    compute_cpc,
    compute_ctr,
    compute_net_value,
    compute_performance_bundle,
    compute_revenue,
    compute_roas,
    compute_secondary_rate_pct,
    evaluate_secondary_limit,
    format_timestamp_ms,
)


class TestMetricsAndRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.toolkit = MarketingDataToolkit(dataset_dir=DATASET_DIR)

    def test_metric_formulas_and_division_by_zero(self) -> None:
        self.assertAlmostEqual(compute_ctr(50, 1000), 0.05)
        self.assertIsNone(compute_ctr(50, 0))
        self.assertIsNone(compute_ctr(None, 1000))
        self.assertEqual(compute_ctr(0, 1000), 0.0)

        self.assertAlmostEqual(compute_cpc(100.0, 50), 2.0)
        self.assertIsNone(compute_cpc(100.0, 0))

        self.assertAlmostEqual(compute_conversion_rate(10, 50), 0.2)
        self.assertIsNone(compute_conversion_rate(10, 0))

        self.assertAlmostEqual(compute_cpa(72.0, 12), 6.0)
        self.assertIsNone(compute_cpa(72.0, 0))
        self.assertIsNone(compute_cpa(72.0, None))

        self.assertAlmostEqual(compute_revenue(19, 26.0, 0.0), 494.0)
        self.assertAlmostEqual(compute_revenue(10, 30.0, 5.0), 250.0)
        self.assertIsNone(compute_revenue(None, 26.0))

        self.assertAlmostEqual(compute_roas(494.0, 58.0), round(494.0 / 58.0, 4))
        self.assertIsNone(compute_roas(494.0, 0.0))

        self.assertAlmostEqual(compute_net_value(19, 58.0, 26.0), 436.0)
        self.assertEqual(compute_secondary_rate_pct(1, 25), 4.0)
        self.assertIsNone(compute_secondary_rate_pct(None, 25))
        self.assertIsNone(compute_secondary_rate_pct(0, 0))

        self.assertTrue(evaluate_secondary_limit(4.0, "<=", 10.0))
        self.assertFalse(evaluate_secondary_limit(12.0, "<=", 10.0))
        self.assertTrue(evaluate_secondary_limit(85.0, ">=", 80.0))
        self.assertIsNone(evaluate_secondary_limit(None, "<=", 10.0))

    def test_bundle_distinguishes_zero_from_missing(self) -> None:
        zero_conv = compute_performance_bundle(1000, 100, 50.0, 0, outcome_value_usd=20.0)
        self.assertEqual(zero_conv["conversions"], 0)
        self.assertIsNone(zero_conv["cpa_usd"])
        self.assertEqual(zero_conv["revenue_usd"], 0.0)
        self.assertEqual(zero_conv["net_value_usd"], -50.0)

        missing_conv = compute_performance_bundle(1000, 100, 50.0, None, outcome_value_usd=20.0)
        self.assertIsNone(missing_conv["conversions"])
        self.assertIsNone(missing_conv["cpa_usd"])
        self.assertIsNone(missing_conv["revenue_usd"])
        self.assertIsNone(missing_conv["net_value_usd"])

    def test_timestamp_formatting(self) -> None:
        self.assertEqual(format_timestamp_ms(0), "00:00")
        self.assertEqual(format_timestamp_ms(3000), "00:03")
        self.assertEqual(format_timestamp_ms(7800), "00:07.8")
        self.assertEqual(format_timestamp_ms(10000), "00:10")
        self.assertEqual(format_timestamp_ms(65000), "01:05")

    def test_as_of_cutoff_and_pending_detection_on_case_01(self) -> None:
        perf = self.toolkit.get_performance_by_scope(
            case_id="case_01",
            as_of="2026-06-05",
            objective="cost_per_outcome",
            success_event="first_fulfilled_attributed_app_order",
            secondary_metric="seven_day_uninstall_rate",
            secondary_operator="<=",
            secondary_limit_pct=10.0,
        )
        by_key = {(c["scope_id"], c["ad_id"]): c for c in perf["candidates"]}
        # In case_01, ad_12 in scope_29 has pending uninstalls at 2026-06-05
        seattle_text = by_key[("scope_29", "ad_12")]
        self.assertEqual(seattle_text["primary"]["status"], "confirmed")
        self.assertEqual(seattle_text["primary"]["value"], 10.0)
        self.assertEqual(seattle_text["secondary"]["status"], "pending")
        self.assertIsNone(seattle_text["secondary"]["meets_limit"])

        # Boston ad_12 has active ad_limit max_spend_usd = 55.0
        boston_text = by_key[("scope_110", "ad_12")]
        self.assertEqual(boston_text["effective_max_spend_usd"], 55.0)
        self.assertEqual(boston_text["secondary"]["value"], 4.0)
        self.assertTrue(boston_text["secondary"]["meets_limit"])


if __name__ == "__main__":
    unittest.main()
