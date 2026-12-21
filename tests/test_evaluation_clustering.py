import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from face_toolkit.clustering import (agglomerative_cluster, cluster_stats,
                                    find_duplicates, leader_cluster,
                                    pairwise_matrix)
from face_toolkit.evaluation import (accuracy_at_threshold, auc,
                                     calibration_bins, cmc_curve,
                                     confusion_at_threshold, eer,
                                     evaluate_identification,
                                     evaluate_verification, far_frr,
                                     rank_accuracy, roc_curve,
                                     threshold_for_far)
from face_toolkit.models import Embedding
from face_toolkit.synthetic import SyntheticGenerator

# Perfectly separable toy scores.
SCORES = [0.95, 0.9, 0.85, 0.8, 0.1, 0.2, 0.05, 0.3]
LABELS = [True, True, True, True, False, False, False, False]


class TestEvaluation(unittest.TestCase):
    def test_confusion(self):
        c = confusion_at_threshold(SCORES, LABELS, 0.5)
        self.assertEqual((c["tp"], c["fn"], c["fp"], c["tn"]), (4, 0, 0, 4))

    def test_far_frr(self):
        rates = far_frr(SCORES, LABELS, 0.5)
        self.assertEqual(rates["far"], 0.0)
        self.assertEqual(rates["frr"], 0.0)
        rates = far_frr(SCORES, LABELS, 0.0)
        self.assertEqual(rates["far"], 1.0)

    def test_accuracy(self):
        self.assertEqual(accuracy_at_threshold(SCORES, LABELS, 0.5), 1.0)
        self.assertEqual(accuracy_at_threshold(SCORES, LABELS, 0.92), 0.625)

    def test_roc_curve_monotonic(self):
        curve = roc_curve(SCORES, LABELS)
        self.assertEqual(len(curve), 21)
        tars = [p["tar"] for p in curve]
        self.assertEqual(tars, sorted(tars, reverse=True))

    def test_auc_separable_and_random(self):
        self.assertGreater(auc(SCORES, LABELS), 0.99)
        mixed_scores = [0.5, 0.6, 0.4, 0.55]
        mixed_labels = [True, False, True, False]
        self.assertLess(auc(mixed_scores, mixed_labels), 0.6)

    def test_eer_separable_is_zero(self):
        result = eer(SCORES, LABELS)
        self.assertEqual(result["eer"], 0.0)
        self.assertGreaterEqual(result["threshold"], 0.3)
        self.assertLessEqual(result["threshold"], 0.8)

    def test_threshold_for_far(self):
        threshold = threshold_for_far(SCORES, LABELS, 0.0)
        self.assertEqual(far_frr(SCORES, LABELS, threshold)["far"], 0.0)

    def test_evaluate_verification_keys(self):
        metrics = evaluate_verification(SCORES, LABELS, 0.5)
        for key in ("far", "frr", "eer", "auc", "accuracy", "confusion",
                    "mean_genuine_score", "mean_impostor_score"):
            self.assertIn(key, metrics)
        self.assertGreater(metrics["mean_genuine_score"],
                           metrics["mean_impostor_score"])

    def test_cmc_and_rank_accuracy(self):
        ranks = [1, 1, 2, 5, None]
        curve = cmc_curve(ranks, max_rank=5)
        self.assertAlmostEqual(curve[0]["cmc"], 0.4)
        self.assertAlmostEqual(curve[4]["cmc"], 0.8)
        self.assertAlmostEqual(rank_accuracy(ranks, 2), 0.6)

    def test_evaluate_identification(self):
        metrics = evaluate_identification([1, 1, 1, 2])
        self.assertEqual(metrics["rank1_accuracy"], 0.75)
        self.assertEqual(metrics["not_found"], 0)

    def test_calibration_bins(self):
        bins = calibration_bins(SCORES, LABELS, bins=4)
        self.assertEqual(sum(b["count"] for b in bins), len(SCORES))
        self.assertEqual(bins[-1]["genuine_rate"], 1.0)


class TestClustering(unittest.TestCase):
    def setUp(self):
        gen = SyntheticGenerator(seed=31)
        self.items = []
        for idx in range(3):
            for sample in range(3):
                self.items.append((f"syn-{idx:04d}#{sample}",
                                   gen.sample_embedding(idx, noise=0.05)))

    def test_pairwise_matrix_symmetric(self):
        keys, matrix = pairwise_matrix(self.items[:4])
        self.assertEqual(len(keys), 4)
        self.assertAlmostEqual(matrix[1][2], matrix[2][1])

    def test_leader_cluster_recovers_identities(self):
        clusters = leader_cluster(self.items, threshold=0.6)
        self.assertEqual(len(clusters), 3)
        self.assertTrue(all(c["size"] == 3 for c in clusters))

    def test_agglomerative_cluster(self):
        clusters = agglomerative_cluster(self.items, threshold=0.6)
        self.assertEqual(len(clusters), 3)
        stats = cluster_stats(clusters)
        self.assertEqual(stats["items"], 9)
        self.assertEqual(stats["singletons"], 0)

    def test_find_duplicates(self):
        items = [("a", Embedding((1.0, 0.0))), ("b", Embedding((1.0, 0.01))),
                 ("c", Embedding((0.0, 1.0)))]
        duplicates = find_duplicates(items, threshold=0.99)
        self.assertEqual(len(duplicates), 1)
        self.assertEqual({duplicates[0]["a"], duplicates[0]["b"]}, {"a", "b"})

    def test_cluster_stats_empty(self):
        stats = cluster_stats([])
        self.assertEqual(stats["clusters"], 0)
        self.assertEqual(stats["avg_size"], 0.0)


if __name__ == "__main__":
    unittest.main()
