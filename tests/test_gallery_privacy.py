import os
import sys
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from face_toolkit.config import ToolkitConfig
from face_toolkit.errors import ConsentError, DuplicateError, NotFoundError
from face_toolkit.gallery import Gallery
from face_toolkit.models import Embedding, Identity
from face_toolkit.policies import ThresholdPolicy, fuse_scores, quality_gate
from face_toolkit.privacy import (AuditLog, ConsentRegistry, RetentionPolicy,
                                  anonymize_id, privacy_summary, redact_metadata)
from face_toolkit.synthetic import SyntheticGenerator


def make_gallery(n=6, seed=21, require_consent=True):
    config = ToolkitConfig(seed=seed, require_consent=require_consent)
    consents, audit = ConsentRegistry(), AuditLog()
    gallery = Gallery(config, consents, audit)
    gen = SyntheticGenerator(seed=seed)
    for identity in gen.make_dataset(n, 3):
        consents.grant(identity.consent_id, identity.identity_id)
        gallery.enroll(identity)
    return gallery, gen, consents, audit


class TestGallery(unittest.TestCase):
    def test_enroll_and_stats(self):
        gallery, *_ = make_gallery()
        stats = gallery.stats()
        self.assertEqual(stats["identities"], 6)
        self.assertEqual(stats["templates"], 18)
        self.assertIn("syn-0000", gallery)

    def test_duplicate_enroll_rejected(self):
        gallery, gen, *_ = make_gallery()
        with self.assertRaises(DuplicateError):
            gallery.enroll(gen.make_identity(0))

    def test_enroll_without_consent_rejected(self):
        gallery = Gallery(ToolkitConfig())
        identity = SyntheticGenerator(seed=1).make_identity(0)
        identity.consent_id = ""
        with self.assertRaises(ConsentError):
            gallery.enroll(identity)

    def test_verify_genuine_and_impostor(self):
        gallery, gen, *_ = make_gallery()
        genuine = gallery.verify(gen.make_probe(2), "syn-0002")
        impostor = gallery.verify(gen.make_probe(2), "syn-0003")
        self.assertTrue(genuine.matched)
        self.assertFalse(impostor.matched)
        self.assertGreater(genuine.score, impostor.score)

    def test_identify_rank_one(self):
        gallery, gen, *_ = make_gallery()
        result = gallery.identify(gen.make_probe(4), top_k=3)
        self.assertTrue(result.identified)
        self.assertEqual(result.best.identity_id, "syn-0004")
        self.assertEqual(len(result.matches), 3)
        self.assertEqual(result.searched, 6)

    def test_identify_unknown_probe_not_identified(self):
        gallery, gen, *_ = make_gallery()
        result = gallery.identify(gen.impostor_embedding())
        # A random vector may occasionally clear a low bar; with the
        # default threshold it must not be a confident identification
        # for this fixed seed.
        self.assertFalse(result.identified)

    def test_remove_and_missing(self):
        gallery, *_ = make_gallery()
        gallery.remove("syn-0001")
        self.assertEqual(len(gallery), 5)
        with self.assertRaises(NotFoundError):
            gallery.get("syn-0001")
        with self.assertRaises(NotFoundError):
            gallery.remove("syn-9999")

    def test_add_template(self):
        gallery, gen, *_ = make_gallery()
        gallery.add_template("syn-0000", gen.make_probe(0))
        self.assertEqual(gallery.get("syn-0000").template_count, 4)

    def test_gallery_serialization_round_trip(self):
        gallery, gen, consents, _ = make_gallery()
        clone = Gallery.from_dict(gallery.to_dict(), consents)
        self.assertEqual(len(clone), len(gallery))
        self.assertTrue(clone.verify(gen.make_probe(1), "syn-0001").matched)

    def test_decide_uses_policy(self):
        gallery, gen, *_ = make_gallery()
        decision = gallery.decide(gen.make_probe(3), quality=1.0)
        self.assertTrue(decision["accepted"])


class TestPrivacy(unittest.TestCase):
    def test_consent_lifecycle_blocks_matching(self):
        gallery, gen, consents, _ = make_gallery()
        identity = gallery.get("syn-0002")
        consents.revoke(identity.consent_id)
        self.assertFalse(consents.is_active(identity.consent_id))
        result = gallery.verify(gen.make_probe(2), "syn-0002")
        self.assertFalse(result.matched)
        self.assertIn("consent", result.reason)
        identified = gallery.identify(gen.make_probe(2))
        self.assertNotIn("syn-0002",
                         [m.identity_id for m in identified.matches])

    def test_consent_expiry(self):
        registry = ConsentRegistry()
        record = registry.grant("c1", "syn-1", ttl_days=-1)
        self.assertFalse(record.active)
        with self.assertRaises(ConsentError):
            registry.require_active("c1", "syn-1")

    def test_audit_log(self):
        gallery, gen, consents, audit = make_gallery(n=2)
        gallery.verify(gen.make_probe(0), "syn-0000")
        actions = [e["action"] for e in audit.events()]
        self.assertIn("enroll", actions)
        self.assertIn("verify", actions)
        seqs = [e["seq"] for e in audit.export()]
        self.assertEqual(seqs, sorted(seqs))

    def test_retention_purge(self):
        gallery, *_ = make_gallery(n=3)
        old = gallery.get("syn-0000")
        old.created_at = time.time() - 400 * 86400
        purged = RetentionPolicy(365).purge_expired(gallery)
        self.assertEqual(purged, ["syn-0000"])
        self.assertEqual(len(gallery), 2)

    def test_anonymize_and_redact(self):
        self.assertEqual(anonymize_id("syn-1"), anonymize_id("syn-1"))
        self.assertNotEqual(anonymize_id("syn-1"), anonymize_id("syn-2"))
        redacted = redact_metadata({"note": "ok", "token": "abc"})
        self.assertEqual(redacted["token"], "[redacted]")

    def test_privacy_summary(self):
        gallery, gen, consents, audit = make_gallery(n=2)
        summary = privacy_summary(consents, audit, gallery)
        self.assertEqual(summary["consents_active"], 2)
        self.assertEqual(summary["identities"], 2)


class TestPolicies(unittest.TestCase):
    def test_quality_raises_threshold(self):
        policy = ThresholdPolicy(base_threshold=0.5)
        self.assertGreater(policy.effective_threshold(0.2),
                           policy.effective_threshold(1.0))
        self.assertFalse(policy.decide(0.52, quality=0.0)["accepted"])
        self.assertTrue(policy.decide(0.52, quality=1.0)["accepted"])

    def test_margin_rule(self):
        from face_toolkit.models import Match
        policy = ThresholdPolicy(base_threshold=0.5, margin=0.1)
        close = [Match("a", "a", 0.9, 0.1, 1), Match("b", "b", 0.85, 0.15, 2)]
        self.assertFalse(policy.decide_identification(close)["accepted"])
        clear = [Match("a", "a", 0.9, 0.1, 1), Match("b", "b", 0.5, 0.5, 2)]
        self.assertTrue(policy.decide_identification(clear)["accepted"])

    def test_fuse_scores(self):
        self.assertEqual(fuse_scores([0.2, 0.8], method="max"), 0.8)
        self.assertAlmostEqual(fuse_scores([0.2, 0.8]), 0.5)
        self.assertAlmostEqual(
            fuse_scores([0.0, 1.0], weights=[3, 1]), 0.25)
        self.assertAlmostEqual(fuse_scores([0.1, 0.5, 0.9], method="median"), 0.5)

    def test_quality_gate(self):
        self.assertTrue(quality_gate(0.9)["passed"])
        self.assertFalse(quality_gate(0.1)["passed"])


if __name__ == "__main__":
    unittest.main()
