import unittest

from benchmark import summarize


class BenchmarkSummaryTests(unittest.TestCase):
    def test_completed_samples_and_nearest_rank_p95(self):
        samples = [
            {"status": "completed", "timings": {"end_to_end_ms": latency},
             "executed_evidence_tools": ["search_play_knowledge"], "route_matches": True}
            for latency in range(1, 21)
        ]
        samples.append({"status": "exhausted", "timings": {"end_to_end_ms": 500},
                        "executed_evidence_tools": [], "route_matches": False})
        actual = summarize(samples)
        self.assertEqual(actual["sample_count"], 21)
        self.assertEqual(actual["latency_sample_count"], 20)
        self.assertEqual(actual["median_ms"], 10.5)
        self.assertEqual(actual["p95_ms"], 19)
        self.assertEqual(actual["failure_rate"], 1 / 21)
        self.assertEqual(actual["route_match_count"], 20)
        self.assertEqual(actual["tool_route_counts"], {"search_play_knowledge": 20, "none": 1})

    def test_no_observed_latencies(self):
        actual = summarize([{"status": "process_error", "route_matches": False}])
        self.assertIsNone(actual["median_ms"])
        self.assertIsNone(actual["p95_ms"])
        self.assertEqual(actual["tool_route_counts"], {"unobserved": 1})


if __name__ == "__main__":
    unittest.main()
