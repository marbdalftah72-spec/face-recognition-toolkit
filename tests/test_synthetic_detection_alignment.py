import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from face_toolkit.alignment import (CANONICAL, align_to_canonical,
                                    alignment_error, apply_transform,
                                    estimate_similarity_transform,
                                    normalize_landmarks, pose_proxy)
from face_toolkit.detection import (BlobDetector, filter_detections,
                                    non_max_suppression, sort_detections)
from face_toolkit.embedding import cosine_similarity
from face_toolkit.geometry import (clip_bbox, expand_bbox, interocular_distance,
                                   iou, landmark_centroid, scale_bbox)
from face_toolkit.models import BoundingBox, FaceDetection, Landmark
from face_toolkit.synthetic import SyntheticGenerator


class TestSynthetic(unittest.TestCase):
    def test_deterministic_prototypes(self):
        a = SyntheticGenerator(seed=5).prototype(3)
        b = SyntheticGenerator(seed=5).prototype(3)
        self.assertEqual(a, b)
        self.assertNotEqual(a, SyntheticGenerator(seed=6).prototype(3))

    def test_dataset_shape(self):
        data = SyntheticGenerator(seed=1).make_dataset(4, 2)
        self.assertEqual(len(data), 4)
        self.assertTrue(all(i.template_count == 2 for i in data))
        self.assertTrue(all(i.synthetic for i in data))

    def test_genuine_closer_than_impostor(self):
        gen = SyntheticGenerator(seed=2)
        probe = gen.make_probe(0, noise=0.05)
        self.assertGreater(cosine_similarity(probe, gen.prototype(0)),
                           cosine_similarity(probe, gen.prototype(1)))

    def test_verification_pairs_balanced(self):
        pairs = SyntheticGenerator(seed=3).make_verification_pairs(5, 4)
        self.assertEqual(len(pairs), 40)
        self.assertEqual(sum(1 for p in pairs if p["genuine"]), 20)

    def test_scene_and_landmarks(self):
        gen = SyntheticGenerator(seed=4)
        scene = gen.make_scene(n_faces=3, duplicates=2)
        self.assertEqual(len(scene), 5)
        self.assertEqual(len(scene[0].landmarks), 5)

    def test_blob_image(self):
        image = SyntheticGenerator(seed=4).make_blob_image(48, 48, n_blobs=2)
        self.assertEqual(len(image["pixels"]), 48)
        self.assertEqual(len(image["blobs"]), 2)


class TestGeometryDetection(unittest.TestCase):
    def test_iou(self):
        a, b = BoundingBox(0, 0, 10, 10), BoundingBox(5, 0, 10, 10)
        self.assertAlmostEqual(iou(a, a), 1.0)
        self.assertAlmostEqual(iou(a, b), 50 / 150)
        self.assertEqual(iou(a, BoundingBox(100, 100, 5, 5)), 0.0)

    def test_expand_clip_scale(self):
        box = BoundingBox(10, 10, 20, 20)
        self.assertGreater(expand_bbox(box, 0.1).area, box.area)
        clipped = clip_bbox(BoundingBox(-5, -5, 100, 100), 50, 50)
        self.assertLessEqual(clipped.x2, 50)
        self.assertAlmostEqual(scale_bbox(box, 2).area, box.area * 4)
        self.assertEqual(scale_bbox(box, 2).center, box.center)

    def test_landmark_helpers(self):
        gen = SyntheticGenerator(seed=8)
        det = gen.make_detection()
        cx, cy = landmark_centroid(det.landmarks)
        self.assertTrue(det.bbox.contains_point(cx, cy))
        self.assertGreater(interocular_distance(det.landmarks), 0)

    def test_nms_removes_duplicates(self):
        base = FaceDetection(BoundingBox(0, 0, 50, 60), 0.95)
        dupe = FaceDetection(BoundingBox(2, 2, 50, 60), 0.80)
        far = FaceDetection(BoundingBox(200, 200, 50, 60), 0.70)
        kept = non_max_suppression([dupe, far, base], 0.45)
        self.assertEqual(len(kept), 2)
        self.assertIs(kept[0], base)

    def test_filter_and_sort(self):
        dets = [FaceDetection(BoundingBox(0, 0, 10, 10), 0.4),
                FaceDetection(BoundingBox(20, 0, 30, 30), 0.9)]
        self.assertEqual(len(filter_detections(dets, min_confidence=0.5)), 1)
        self.assertEqual(sort_detections(dets)[0].confidence, 0.9)
        self.assertEqual(sort_detections(dets, "left_to_right")[0].bbox.x, 0)

    def test_blob_detector_finds_blobs(self):
        image = SyntheticGenerator(seed=9).make_blob_image(64, 64, n_blobs=2)
        detections = BlobDetector().detect(image)
        self.assertGreaterEqual(len(detections), 1)
        self.assertTrue(all(0 < d.confidence <= 1 for d in detections))

    def test_blob_detector_empty_image(self):
        image = {"width": 16, "height": 16,
                 "pixels": [[0.0] * 16 for _ in range(16)], "blobs": []}
        self.assertEqual(BlobDetector().detect(image), [])


class TestAlignment(unittest.TestCase):
    def test_normalize_landmarks(self):
        normalized = normalize_landmarks(CANONICAL)
        cx, cy = landmark_centroid(normalized)
        self.assertAlmostEqual(cx, 0.0, places=9)
        self.assertAlmostEqual(cy, 0.0, places=9)

    def test_transform_recovers_scale_and_shift(self):
        moved = tuple(Landmark(p.name, p.x * 2 + 10, p.y * 2 + 20)
                      for p in CANONICAL)
        scale, angle, tx, ty = estimate_similarity_transform(CANONICAL, moved)
        self.assertAlmostEqual(scale, 2.0, places=6)
        self.assertAlmostEqual(angle, 0.0, places=6)
        restored = apply_transform(CANONICAL, (scale, angle, tx, ty))
        for got, want in zip(restored, moved):
            self.assertAlmostEqual(got.x, want.x, places=6)
            self.assertAlmostEqual(got.y, want.y, places=6)

    def test_align_to_canonical_low_error(self):
        gen = SyntheticGenerator(seed=11)
        det = gen.make_detection()
        self.assertLess(alignment_error(det.landmarks), 0.05)
        aligned, _ = align_to_canonical(det.landmarks)
        self.assertEqual(len(aligned), 5)

    def test_pose_proxy_frontal_near_zero(self):
        pose = pose_proxy(CANONICAL)
        self.assertAlmostEqual(pose["yaw"], 0.0, places=6)
        self.assertAlmostEqual(pose["roll"], 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
