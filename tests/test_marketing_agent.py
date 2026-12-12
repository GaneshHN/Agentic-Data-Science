import unittest

from marketing_agent import analyze_campaign


class MarketingAgentTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {
                "platform": "Search",
                "placement": "Top",
                "ad_id": "ad-1",
                "impressions": 1000,
                "clicks": 100,
                "conversions": 10,
                "spend": 100,
                "revenue": 500,
            },
            {
                "platform": "Social",
                "placement": "Feed",
                "ad_id": "ad-2",
                "impressions": 2000,
                "clicks": 100,
                "conversions": 5,
                "spend": 100,
                "revenue": 200,
            },
        ]

    def test_evaluates_ads_and_allocates_by_selected_objective(self):
        result = analyze_campaign(self.rows, {"budget": 600, "objective": "revenue"})

        self.assertEqual(result["ads"][0]["ctr"], 0.1)
        self.assertEqual(result["ads"][0]["conversion_rate"], 0.1)
        self.assertEqual(result["ads"][0]["cpa"], 10)
        self.assertEqual(result["ads"][0]["roas"], 5)
        self.assertEqual(result["recommendations"][0]["platform"], "Search")
        self.assertEqual(result["recommendations"][0]["budget"], 428.57)
        self.assertEqual(result["recommendations"][1]["budget"], 171.43)
        self.assertEqual(sum(row["budget"] for row in result["recommendations"]), 600)
        self.assertEqual(result["projected_revenue"], 2485.71)

    def test_applies_platform_and_performance_requirements(self):
        result = analyze_campaign(
            self.rows,
            {
                "budget": 300,
                "objective": "conversions",
                "allowed_platforms": ["Social"],
                "target_roas": 2.5,
            },
        )

        self.assertEqual(len(result["recommendations"]), 1)
        self.assertEqual(result["recommendations"][0]["platform"], "Social")
        self.assertEqual(result["recommendations"][0]["budget"], 300)
        self.assertFalse(result["targets_met"])
        self.assertIn("No channel met", result["notes"][1])

    def test_target_filters_channels_when_a_match_exists(self):
        result = analyze_campaign(
            self.rows, {"budget": 300, "target_roas": 4, "max_cpa": 12}
        )

        self.assertEqual(len(result["recommendations"]), 1)
        self.assertEqual(result["recommendations"][0]["platform"], "Search")
        self.assertTrue(result["targets_met"])

    def test_respects_channel_budget_limits(self):
        result = analyze_campaign(
            self.rows,
            {
                "budget": 600,
                "min_channel_budget": 100,
                "max_channel_budget": 400,
            },
        )

        self.assertEqual(
            sorted(row["budget"] for row in result["recommendations"]), [214.29, 385.71]
        )

    def test_rounding_preserves_the_full_budget(self):
        rows = [
            dict(self.rows[0], platform=platform, spend=10, revenue=10)
            for platform in ("A", "B", "C")
        ]
        result = analyze_campaign(rows, {"budget": 100})

        self.assertEqual(
            sum(row["budget"] for row in result["recommendations"]), 100
        )

    def test_rejects_invalid_campaign_metrics_and_infeasible_limits(self):
        invalid_rows = [dict(self.rows[0], clicks=1001)]
        with self.assertRaisesRegex(ValueError, "clicks cannot exceed impressions"):
            analyze_campaign(invalid_rows, {"budget": 100})
        with self.assertRaisesRegex(ValueError, "budget is too small"):
            analyze_campaign(
                self.rows, {"budget": 100, "min_channel_budget": 60}
            )

    def test_rejects_unknown_requirements(self):
        with self.assertRaisesRegex(ValueError, "unknown requirement"):
            analyze_campaign(self.rows, {"budget": 100, "audience": "new"})
        with self.assertRaisesRegex(ValueError, "requirements must be a JSON object"):
            analyze_campaign(self.rows, [])


if __name__ == "__main__":
    unittest.main()
