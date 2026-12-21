import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from face_toolkit.api import ToolkitAPI
from face_toolkit.cli import main as cli_main
from face_toolkit.config import ToolkitConfig
from face_toolkit.pipeline import RecognitionPipeline
from face_toolkit.reporting import (evaluation_report, full_report,
                                    gallery_report, html_report, json_report)
from face_toolkit.storage import (export_identities_csv, export_scores_csv,
                                  import_scores_csv, load_gallery, load_json,
                                  save_gallery, save_json)


class TestPipeline(unittest.TestCase):
    def test_run_demo(self):
        demo = RecognitionPipeline(ToolkitConfig(seed=41)).run_demo(10)
        self.assertTrue(demo["synthetic_only"])
        self.assertEqual(demo["gallery"]["identities"], 10)
        self.assertGreaterEqual(demo["batch_identify_accuracy"], 0.9)
        self.assertLess(demo["verification"]["eer"], 0.1)
        self.assertGreaterEqual(demo["identification"]["rank1_accuracy"], 0.9)

    def test_process_scene_nms(self):
        pipeline = RecognitionPipeline(ToolkitConfig(seed=42))
        scene = pipeline.process_scene(n_faces=3, duplicates=3)
        self.assertEqual(scene["raw_detections"], 6)
        self.assertLessEqual(scene["kept_detections"], 6)
        self.assertIn("pose", scene["detections"][0])

    def test_evaluate_shapes(self):
        metrics = RecognitionPipeline(ToolkitConfig(seed=43)).evaluate(10, 3)
        self.assertEqual(metrics["verification"]["pairs"], 60)
        self.assertEqual(len(metrics["scores"]), 60)

    def test_cluster_gallery(self):
        pipeline = RecognitionPipeline(ToolkitConfig(seed=44))
        pipeline.enroll_synthetic(5, samples=2)
        result = pipeline.cluster_gallery(threshold=0.6)
        self.assertEqual(result["stats"]["items"], 10)
        self.assertEqual(result["stats"]["clusters"], 5)

    def test_revoke_stops_identification(self):
        pipeline = RecognitionPipeline(ToolkitConfig(seed=45))
        pipeline.enroll_synthetic(5)
        pipeline.revoke("syn-0001")
        result = pipeline.identify_probe(1)
        self.assertNotIn("syn-0001", [m.identity_id for m in result.matches])

    def test_report_contains_notice(self):
        pipeline = RecognitionPipeline(ToolkitConfig(seed=46))
        pipeline.enroll_synthetic(4)
        report = pipeline.report()
        self.assertIn("synthetic", report.lower())
        self.assertIn("Gallery report", report)


class TestStorageReporting(unittest.TestCase):
    def test_json_round_trip_and_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "nested", "data.json")
            save_json({"a": [1, 2]}, path)
            self.assertEqual(load_json(path), {"a": [1, 2]})
            self.assertFalse(any(name.endswith(".tmp")
                                 for name in os.listdir(os.path.dirname(path))))

    def test_gallery_save_load(self):
        pipeline = RecognitionPipeline(ToolkitConfig(seed=47))
        pipeline.enroll_synthetic(4)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "gallery.json")
            save_gallery(pipeline.gallery, path)
            loaded = load_gallery(path, pipeline.consents)
            self.assertEqual(len(loaded), 4)

    def test_csv_exports(self):
        pipeline = RecognitionPipeline(ToolkitConfig(seed=48))
        pipeline.enroll_synthetic(3)
        with tempfile.TemporaryDirectory() as tmp:
            identities_csv = os.path.join(tmp, "identities.csv")
            export_identities_csv(pipeline.gallery, identities_csv)
            with open(identities_csv) as handle:
                self.assertEqual(len(handle.readlines()), 4)  # header + 3
            scores_csv = os.path.join(tmp, "scores.csv")
            export_scores_csv([0.9, 0.1], [True, False], scores_csv)
            scores, labels = import_scores_csv(scores_csv)
            self.assertEqual(scores, [0.9, 0.1])
            self.assertEqual(labels, [True, False])

    def test_reports(self):
        pipeline = RecognitionPipeline(ToolkitConfig(seed=49))
        pipeline.enroll_synthetic(3)
        markdown = gallery_report(pipeline.gallery)
        self.assertIn("syn-0000", markdown)
        html = html_report(markdown)
        self.assertIn("<table>", html)
        self.assertIn("<h1>", html)
        payload = json.loads(json_report({"x": 1}))
        self.assertTrue(payload["synthetic_only"])
        ev = evaluation_report({"far": 0.01, "confusion": {"tp": 3}})
        self.assertIn("Confusion", ev)
        self.assertIn("Privacy", full_report(
            pipeline.gallery, privacy={"consents_active": 3}))

    def test_html_escapes_content(self):
        html = html_report("# Title\n\n<script>alert(1)</script>\n")
        self.assertNotIn("<script>alert", html)
        self.assertIn("&lt;script&gt;", html)


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.api = ToolkitAPI(ToolkitConfig(seed=51))

    def test_health_and_stats(self):
        status, body = self.api.handle("GET", "/health")
        self.assertEqual(status, 200)
        self.assertTrue(body["synthetic_only"])
        status, body = self.api.handle("GET", "/stats")
        self.assertEqual(body["gallery"]["identities"], 0)

    def test_synthetic_enroll_identify_verify_flow(self):
        status, body = self.api.handle("POST", "/identities/synthetic",
                                       {"count": 6})
        self.assertEqual(status, 201)
        self.assertEqual(len(body["enrolled"]), 6)
        status, body = self.api.handle("POST", "/identify",
                                       {"probe_index": 2, "top_k": 3})
        self.assertEqual(status, 200)
        self.assertTrue(body["identification"]["identified"])
        self.assertEqual(body["identification"]["matches"][0]["identity_id"],
                         "syn-0002")
        status, body = self.api.handle(
            "POST", "/verify", {"probe_index": 2, "identity_id": "syn-0002"})
        self.assertTrue(body["verification"]["matched"])
        status, body = self.api.handle(
            "POST", "/verify", {"probe_index": 2, "identity_id": "syn-0003"})
        self.assertFalse(body["verification"]["matched"])

    def test_identity_crud_and_errors(self):
        self.api.handle("POST", "/identities/synthetic", {"count": 3})
        status, body = self.api.handle("GET", "/identities/syn-0001")
        self.assertEqual(status, 200)
        status, _ = self.api.handle("DELETE", "/identities/syn-0001")
        self.assertEqual(status, 200)
        status, body = self.api.handle("GET", "/identities/syn-0001")
        self.assertEqual(status, 404)
        status, body = self.api.handle("GET", "/nope")
        self.assertEqual(status, 404)
        self.assertEqual(body["error"], "route_not_found")

    def test_consent_revoke_via_api(self):
        self.api.handle("POST", "/identities/synthetic", {"count": 4})
        status, _ = self.api.handle("POST", "/consent/revoke",
                                    {"consent_id": "consent-0001"})
        self.assertEqual(status, 200)
        status, body = self.api.handle(
            "POST", "/verify", {"probe_index": 1, "identity_id": "syn-0001"})
        self.assertFalse(body["verification"]["matched"])

    def test_evaluate_and_report_routes(self):
        self.api.handle("POST", "/identities/synthetic", {"count": 4})
        status, body = self.api.handle("POST", "/evaluate",
                                       {"n_identities": 8,
                                        "pairs_per_identity": 2})
        self.assertEqual(status, 200)
        self.assertIn("eer", body["verification"])
        status, body = self.api.handle("GET", "/report")
        self.assertIn("Gallery report", body["report_markdown"])
        status, body = self.api.handle("GET", "/audit")
        self.assertGreater(len(body["events"]), 0)

    def test_bad_request_is_400(self):
        status, body = self.api.handle("POST", "/verify", {})
        self.assertEqual(status, 400)
        self.assertFalse(body["ok"])


class TestCLI(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli_main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_info(self):
        code, out, _ = self.run_cli(["info"])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["synthetic_only"])

    def test_demo(self):
        code, out, _ = self.run_cli(["demo", "--identities", "6"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["gallery"]["identities"], 6)

    def test_evaluate_and_scene(self):
        code, out, _ = self.run_cli(["evaluate", "--identities", "8",
                                     "--pairs", "2"])
        self.assertEqual(code, 0)
        self.assertIn("verification", json.loads(out))
        code, out, _ = self.run_cli(["scene"])
        self.assertEqual(code, 0)
        self.assertIn("kept_detections", json.loads(out))

    def test_generate_identify_verify_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            gallery_path = os.path.join(tmp, "gallery.json")
            code, out, _ = self.run_cli(["generate", "--count", "6",
                                         "--out", gallery_path])
            self.assertEqual(code, 0)
            self.assertTrue(os.path.exists(gallery_path))
            code, out, _ = self.run_cli(["identify", "--probe-index", "2",
                                         "--gallery", gallery_path])
            self.assertEqual(code, 0)
            self.assertTrue(json.loads(out)["identified"])
            code, out, _ = self.run_cli(["verify", "--probe-index", "2",
                                         "--claimed-index", "2"])
            self.assertTrue(json.loads(out)["matched"])
            code, out, _ = self.run_cli(["verify", "--probe-index", "2",
                                         "--claimed-index", "3"])
            self.assertFalse(json.loads(out)["matched"])
            report_path = os.path.join(tmp, "report.html")
            code, out, _ = self.run_cli(["report", "--format", "html",
                                         "--out", report_path])
            self.assertEqual(code, 0)
            with open(report_path) as handle:
                self.assertIn("<html", handle.read())


if __name__ == "__main__":
    unittest.main()
