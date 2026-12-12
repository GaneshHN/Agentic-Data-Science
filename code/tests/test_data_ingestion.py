"""Tests for Phase 2 (Data Ingestion) and Phase 3 (Marketing Request Understanding)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_tools import MarketingDataToolkit
from request_parser import build_request_context, load_marketing_requests, parse_campaign_brief


class TestDataIngestionAndRequestParsing(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.toolkit = MarketingDataToolkit(dataset_dir=DATASET_DIR)

    def test_validate_all_data_sources(self) -> None:
        res = self.toolkit.validate_data_sources()
        self.assertTrue(res["valid"], msg=res["issues"])
        self.assertEqual(res["campaign_briefs_indexed"], 30)
        self.assertEqual(res["table_counts"]["ads"], 221)
        self.assertEqual(res["table_counts"]["case_scopes"], 1239)
        self.assertEqual(res["table_counts"]["ab_tests"], 210)

    def test_load_scored_and_sample_requests(self) -> None:
        scored = load_marketing_requests(DATASET_DIR / "marketing_requests.csv")
        samples = load_marketing_requests(DATASET_DIR / "sample_marketing_requests.csv")
        self.assertEqual(len(scored), 500)
        self.assertEqual(len(samples), 37)
        self.assertEqual(samples[0].case_id, "case_01")
        self.assertEqual(samples[0].campaign_id, "campaign_03")

    def test_invalid_csv_handling(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_marketing_requests(DATASET_DIR / "does_not_exist.csv")
        with tempfile.TemporaryDirectory() as tmp:
            bad_csv = Path(tmp) / "bad.csv"
            bad_csv.write_text("case_id,campaign_id\nc1,camp1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_marketing_requests(bad_csv)

            dup_csv = Path(tmp) / "dup.csv"
            header = (DATASET_DIR / "sample_marketing_requests.csv").read_text(encoding="utf-8").splitlines()[0]
            line1 = (DATASET_DIR / "sample_marketing_requests.csv").read_text(encoding="utf-8").splitlines()[1]
            dup_csv.write_text(f"{header}\n{line1}\n{line1}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_marketing_requests(dup_csv)

    def test_invalid_ids_do_not_crash(self) -> None:
        self.assertIn("error", self.toolkit.get_campaign_brief("campaign_999"))
        scopes = self.toolkit.get_case_scopes_and_limits("case_nonexistent", "2026-06-05")
        self.assertEqual(scopes["scopes"], [])
        perf = self.toolkit.get_performance_by_scope(
            "case_nonexistent", "2026-06-05", "cost_per_outcome", "x", "y", "<=", 10.0
        )
        self.assertEqual(perf["candidates"], [])
        ab = self.toolkit.get_ab_tests("case_nonexistent", "campaign_999", "2026-06-05")
        self.assertEqual(ab["comparisons"], [])
        vsegs = self.toolkit.get_video_segments("ad_nonexistent", "2026-06-05")
        self.assertEqual(vsegs["segments"], [])
        media = self.toolkit.inspect_ad_media("ad_nonexistent")
        self.assertIn("error", media)

    def test_request_context_extraction(self) -> None:
        samples = load_marketing_requests(DATASET_DIR / "sample_marketing_requests.csv")
        req = samples[0]  # case_01 Starbucks
        scopes = self.toolkit.get_case_scopes_and_limits(req.case_id, req.as_of)["scopes"]
        brief = self.toolkit.get_campaign_brief(req.campaign_id)
        parsed_brief = parse_campaign_brief(req.campaign_id, brief["brief_file"], brief["content"])
        ctx = build_request_context(req, scopes, parsed_brief)

        self.assertEqual(ctx.case_id, "case_01")
        self.assertEqual(ctx.decision_window_days, 2)
        self.assertTrue(ctx.requires_creative_inspection)
        self.assertTrue(ctx.requires_ab_analysis_or_proposal)
        self.assertGreaterEqual(len(ctx.eligible_placements), 1)
        self.assertEqual(ctx.brief_summary.campaign_id, "campaign_03")


if __name__ == "__main__":
    unittest.main()
