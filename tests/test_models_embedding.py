import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from face_toolkit.config import ToolkitConfig
from face_toolkit.embedding import (centroid, cosine_similarity, distance,
                                    euclidean_distance, interpolate,
                                    manhattan_distance, nearest_neighbours,
                                    normalize, pairwise_similarities, perturb,
                                    quality_score, similarity)
from face_toolkit.errors import ConfigurationError, ValidationError
from face_toolkit.models import BoundingBox, Embedding, FaceDetection, Identity
from face_toolkit.validation import validate_label, validate_metadata, validate_vector


class TestModels(unittest.TestCase):
    def test_bbox_geometry(self):
        box = BoundingBox(10, 20, 30, 40)
        self.assertEqual(box.area, 1200)
        self.assertEqual(box.center, (25.0, 40.0))
        self.assertEqual(box.x2, 40)
        self.assertTrue(box.contains_point(25, 40))
        self.assertFalse(box.contains_point(0, 0))

    def test_bbox_rejects_non_positive(self):
        with self.assertRaises(ValidationError):
            BoundingBox(0, 0, 0, 10)

    def test_bbox_round_trip(self):
        box = BoundingBox(1, 2, 3, 4)
        self.assertEqual(BoundingBox.from_dict(box.to_dict()), box)

    def test_embedding_normalized(self):
        emb = Embedding((3.0, 4.0)).normalized()
        self.assertAlmostEqual(emb.norm, 1.0)
        self.assertEqual(emb.dim, 2)

    def test_embedding_rejects_zero_and_nan(self):
        with self.assertRaises(ValidationError):
            Embedding((0.0, 0.0))
        with self.assertRaises(ValidationError):
            Embedding((float("nan"), 1.0))

    def test_identity_rejects_non_synthetic(self):
        with self.assertRaises(ValidationError):
            Identity("syn-1", "label", synthetic=False)

    def test_identity_add_embedding_dim_check(self):
        identity = Identity("syn-1", "label", [Embedding((1.0, 0.0))])
        with self.assertRaises(ValidationError):
            identity.add_embedding(Embedding((1.0, 0.0, 0.0)))
        identity.add_embedding(Embedding((0.0, 1.0)))
        self.assertEqual(identity.template_count, 2)

    def test_detection_round_trip(self):
        det = FaceDetection(BoundingBox(0, 0, 10, 12), 0.9)
        clone = FaceDetection.from_dict(det.to_dict())
        self.assertEqual(clone.confidence, 0.9)
        self.assertEqual(clone.bbox, det.bbox)

    def test_config_defaults_and_guardrail(self):
        config = ToolkitConfig().validate()
        self.assertTrue(config.synthetic_only)
        with self.assertRaises(ConfigurationError):
            ToolkitConfig(synthetic_only=False).validate()
        with self.assertRaises(ConfigurationError):
            ToolkitConfig(metric="hamming").validate()
        with self.assertRaises(ConfigurationError):
            ToolkitConfig.from_dict({"nope": 1})

    def test_config_round_trip_and_overrides(self):
        config = ToolkitConfig.from_dict(ToolkitConfig(seed=7).to_dict())
        self.assertEqual(config.seed, 7)
        self.assertEqual(config.with_overrides(top_k=3).top_k, 3)


class TestEmbeddingMath(unittest.TestCase):
    def test_cosine_extremes(self):
        self.assertAlmostEqual(cosine_similarity((1, 0), (1, 0)), 1.0)
        self.assertAlmostEqual(cosine_similarity((1, 0), (0, 1)), 0.0)
        self.assertAlmostEqual(cosine_similarity((1, 0), (-1, 0)), -1.0)

    def test_distances(self):
        self.assertAlmostEqual(euclidean_distance((0, 0), (3, 4)), 5.0)
        self.assertAlmostEqual(manhattan_distance((0, 0), (3, 4)), 7.0)
        self.assertAlmostEqual(distance((1, 0), (1, 0), "cosine"), 0.0)

    def test_similarity_metrics_bounded(self):
        for metric in ("cosine", "euclidean", "manhattan"):
            value = similarity((1, 2), (2, 1), metric)
            self.assertGreaterEqual(value, -1.0)
            self.assertLessEqual(value, 1.0)

    def test_dimension_mismatch_raises(self):
        with self.assertRaises(ValidationError):
            cosine_similarity((1, 0), (1, 0, 0))

    def test_centroid_of_identical(self):
        center = centroid([Embedding((1.0, 0.0)), Embedding((1.0, 0.0))])
        self.assertAlmostEqual(center.vector[0], 1.0)

    def test_normalize_and_perturb(self):
        self.assertAlmostEqual(sum(v * v for v in normalize((3, 4))), 1.0)
        import random
        noisy = perturb((1.0, 0.0), noise=0.01, rng=random.Random(1))
        self.assertGreater(cosine_similarity(noisy, (1.0, 0.0)), 0.99)

    def test_quality_score_range(self):
        self.assertGreater(quality_score((0.5, 0.5, 0.5, 0.5)),
                           quality_score((10.0, 0.0, 0.0, 0.0)))

    def test_interpolate_endpoints(self):
        a, b = Embedding((1.0, 0.0)), Embedding((0.0, 1.0))
        self.assertAlmostEqual(interpolate(a, b, 0.0).vector[0], 1.0)
        self.assertAlmostEqual(interpolate(a, b, 1.0).vector[1], 1.0)
        with self.assertRaises(ValidationError):
            interpolate(a, b, 1.5)

    def test_pairwise_and_nearest(self):
        items = [("a", Embedding((1.0, 0.0))), ("b", Embedding((0.0, 1.0)))]
        matrix = pairwise_similarities([e for _, e in items])
        self.assertAlmostEqual(matrix[0][0], 1.0)
        self.assertEqual(nearest_neighbours((1.0, 0.0), items)[0][0], "a")


class TestValidation(unittest.TestCase):
    def test_validate_vector(self):
        self.assertEqual(validate_vector([1, 2], 2), (1.0, 2.0))
        with self.assertRaises(ValidationError):
            validate_vector([1, 2], 3)
        with self.assertRaises(ValidationError):
            validate_vector([0, 0])

    def test_validate_label(self):
        self.assertEqual(validate_label(" syn-01 "), "syn-01")
        with self.assertRaises(ValidationError):
            validate_label("")
        with self.assertRaises(ValidationError):
            validate_label("bad;label")

    def test_validate_metadata_forbidden_keys(self):
        self.assertEqual(validate_metadata({"a": 1}), {"a": 1})
        with self.assertRaises(ValidationError):
            validate_metadata({"password": "x"})


if __name__ == "__main__":
    unittest.main()
