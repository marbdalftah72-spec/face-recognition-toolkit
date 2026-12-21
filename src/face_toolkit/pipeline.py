"""End-to-end pipeline wiring every subsystem together.

Flow: synthetic scene -> blob detection -> NMS -> landmarks/alignment ->
synthetic embedding -> gallery enrollment (with consent) -> verify /
identify -> evaluation -> report.  This is the reference integration
the CLI demo and the API facade both build on.
"""

from .alignment import align_to_canonical, alignment_error, pose_proxy
from .clustering import cluster_stats, leader_cluster
from .config import ToolkitConfig
from .detection import BlobDetector, filter_detections, non_max_suppression
from .evaluation import evaluate_identification, evaluate_verification
from .gallery import Gallery
from .privacy import AuditLog, ConsentRegistry, RetentionPolicy, privacy_summary
from .reporting import full_report
from .synthetic import SyntheticGenerator


class RecognitionPipeline:
    def __init__(self, config=None):
        self.config = (config or ToolkitConfig()).validate()
        self.generator = SyntheticGenerator(seed=self.config.seed,
                                            embedding_dim=self.config.embedding_dim)
        self.consents = ConsentRegistry()
        self.audit = AuditLog()
        self.gallery = Gallery(self.config, self.consents, self.audit)
        self.detector = BlobDetector()
        self.retention = RetentionPolicy(self.config.retention_days)

    # -- enrollment --------------------------------------------------------
    def enroll_synthetic(self, n_identities=10, samples=3, noise=0.08):
        identities = self.generator.make_dataset(n_identities, samples, noise)
        for identity in identities:
            self.consents.grant(identity.consent_id, identity.identity_id)
        self.gallery.enroll_many(identities)
        return identities

    def revoke(self, identity_id):
        identity = self.gallery.get(identity_id)
        return self.consents.revoke(identity.consent_id)

    # -- detection stage -----------------------------------------------------
    def process_scene(self, n_faces=3, duplicates=2):
        scene = self.generator.make_scene(n_faces=n_faces, duplicates=duplicates)
        kept = non_max_suppression(
            filter_detections(scene, self.config.min_detection_confidence),
            self.config.nms_iou_threshold)
        results = []
        for det in kept:
            aligned, transform = align_to_canonical(det.landmarks)
            results.append({
                "detection": det.to_dict(),
                "alignment_error": alignment_error(det.landmarks),
                "transform": {"scale": transform[0], "angle": transform[1],
                              "tx": transform[2], "ty": transform[3]},
                "pose": pose_proxy(det.landmarks),
                "aligned_landmarks": [lm.to_dict() for lm in aligned],
            })
        return {"raw_detections": len(scene), "kept_detections": len(kept),
                "detections": results}

    def process_blob_image(self, n_blobs=2):
        image = self.generator.make_blob_image(n_blobs=n_blobs)
        detections = self.detector.detect(image)
        return {"image": {"width": image["width"], "height": image["height"]},
                "blobs_planted": len(image["blobs"]),
                "detections": [d.to_dict() for d in detections]}

    # -- matching stage ------------------------------------------------------
    def verify_probe(self, identity_index, claimed_id=None, noise=0.08):
        probe = self.generator.make_probe(identity_index, noise)
        claimed = claimed_id or f"syn-{identity_index:04d}"
        return self.gallery.verify(probe, claimed)

    def identify_probe(self, identity_index, noise=0.08, top_k=None):
        probe = self.generator.make_probe(identity_index, noise)
        return self.gallery.identify(probe, top_k=top_k)

    def batch_identify(self, identity_indices, noise=0.08):
        results = []
        for idx in identity_indices:
            result = self.identify_probe(idx, noise)
            best = result.best
            results.append({
                "true_identity": f"syn-{idx:04d}",
                "predicted": best.identity_id if best else None,
                "score": best.score if best else 0.0,
                "correct": bool(best) and best.identity_id == f"syn-{idx:04d}"
                           and result.identified,
            })
        return results

    # -- evaluation ------------------------------------------------------------
    def evaluate(self, n_identities=20, pairs_per_identity=5, noise=0.08):
        """Verification + identification metrics on fresh synthetic probes.

        Uses a throwaway gallery so evaluation never disturbs live state.
        """
        generator = SyntheticGenerator(seed=self.config.seed + 1,
                                       embedding_dim=self.config.embedding_dim)
        consents = ConsentRegistry()
        gallery = Gallery(self.config, consents, AuditLog())
        identities = generator.make_dataset(n_identities, 3, noise=noise)
        for identity in identities:
            consents.grant(identity.consent_id, identity.identity_id)
        gallery.enroll_many(identities)

        pairs = generator.make_verification_pairs(n_identities,
                                                  pairs_per_identity, noise)
        scores, labels = [], []
        for pair in pairs:
            claimed = f"syn-{pair['claimed_index']:04d}"
            result = gallery.verify(pair["probe"], claimed)
            scores.append(result.score)
            labels.append(pair["genuine"])
        verification = evaluate_verification(scores, labels,
                                             self.config.threshold)

        ranks = []
        for idx in range(n_identities):
            probe = generator.make_probe(idx, noise)
            result = gallery.identify(probe, top_k=n_identities)
            rank = None
            for match in result.matches:
                if match.identity_id == f"syn-{idx:04d}":
                    rank = match.rank
                    break
            ranks.append(rank)
        identification = evaluate_identification(ranks, max_rank=10)
        return {"verification": verification, "identification": identification,
                "scores": scores, "labels": labels}

    def cluster_gallery(self, threshold=0.55):
        items = []
        for identity in self.gallery.list_identities():
            for i, emb in enumerate(identity.embeddings):
                items.append((f"{identity.identity_id}#{i}", emb))
        clusters = leader_cluster(items, threshold, self.config.metric)
        return {"clusters": clusters, "stats": cluster_stats(clusters)}

    # -- reporting / demo -------------------------------------------------------
    def report(self, with_evaluation=True):
        verification = identification = None
        if with_evaluation:
            metrics = self.evaluate()
            verification = metrics["verification"]
            identification = metrics["identification"]
        return full_report(self.gallery, verification, identification,
                           privacy_summary(self.consents, self.audit,
                                           self.gallery))

    def run_demo(self, n_identities=12):
        self.enroll_synthetic(n_identities)
        scene = self.process_scene()
        blobs = self.process_blob_image()
        batch = self.batch_identify(range(n_identities))
        metrics = self.evaluate()
        return {
            "synthetic_only": True,
            "gallery": self.gallery.stats(),
            "scene": {"raw": scene["raw_detections"],
                      "kept": scene["kept_detections"]},
            "blob_image": {"planted": blobs["blobs_planted"],
                           "detected": len(blobs["detections"])},
            "batch_identify_accuracy": (
                sum(1 for r in batch if r["correct"]) / len(batch) if batch else 0.0),
            "verification": {k: v for k, v in metrics["verification"].items()
                             if k != "confusion"},
            "identification": {k: v for k, v in metrics["identification"].items()
                               if k != "cmc"},
            "privacy": privacy_summary(self.consents, self.audit, self.gallery),
            "audit_events": len(self.audit),
        }
