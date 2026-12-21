"""The gallery: enrollment, 1:1 verification and 1:N identification.

Scoring uses the best template match per identity (max fusion), which is
robust when an identity has several synthetic samples.  Consent is
enforced on enrollment and re-checked on every match when a registry is
attached, so revoking consent immediately stops identification.
"""

from .config import ToolkitConfig
from .embedding import centroid, distance, similarity
from .errors import ConsentError, DuplicateError, NotFoundError, ValidationError
from .models import IdentificationResult, Identity, Match, VerificationResult
from .policies import ThresholdPolicy, fuse_scores
from .validation import (validate_embedding, validate_label, validate_metadata,
                         validate_threshold, validate_top_k)


class Gallery:
    def __init__(self, config=None, consent_registry=None, audit_log=None):
        self.config = (config or ToolkitConfig()).validate()
        self.consent_registry = consent_registry
        self.audit_log = audit_log
        self.policy = ThresholdPolicy(base_threshold=self.config.threshold)
        self._identities = {}

    # -- container protocol ----------------------------------------------
    def __len__(self):
        return len(self._identities)

    def __contains__(self, identity_id):
        return identity_id in self._identities

    def _audit(self, action, identity_id="", detail=None):
        if self.audit_log is not None:
            self.audit_log.record(action, identity_id, detail)

    # -- enrollment --------------------------------------------------------
    def enroll(self, identity):
        if not isinstance(identity, Identity):
            identity = Identity.from_dict(identity)
        identity.label = validate_label(identity.label)
        identity.metadata = validate_metadata(identity.metadata)
        if identity.identity_id in self._identities:
            raise DuplicateError(f"identity {identity.identity_id!r} already enrolled")
        if not identity.embeddings:
            raise ValidationError("identity needs at least one embedding")
        for emb in identity.embeddings:
            validate_embedding(emb, self.config.embedding_dim)
            if emb.quality < self.config.min_quality:
                raise ValidationError(
                    f"template quality {emb.quality} below minimum "
                    f"{self.config.min_quality}")
        if self.config.require_consent:
            if not identity.consent_id:
                raise ConsentError("enrollment requires a consent_id")
            if self.consent_registry is not None:
                self.consent_registry.require_active(
                    identity.consent_id, identity.identity_id)
        self._identities[identity.identity_id] = identity
        self._audit("enroll", identity.identity_id,
                    {"templates": identity.template_count})
        return identity

    def enroll_many(self, identities):
        return [self.enroll(i) for i in identities]

    def add_template(self, identity_id, embedding):
        identity = self.get(identity_id)
        emb = validate_embedding(embedding, self.config.embedding_dim)
        identity.add_embedding(emb)
        self._audit("add_template", identity_id,
                    {"templates": identity.template_count})
        return identity

    def remove(self, identity_id):
        if identity_id not in self._identities:
            raise NotFoundError(f"unknown identity {identity_id!r}")
        removed = self._identities.pop(identity_id)
        self._audit("remove", identity_id)
        return removed

    def clear(self):
        count = len(self._identities)
        self._identities.clear()
        self._audit("clear", detail={"removed": count})
        return count

    def get(self, identity_id):
        identity = self._identities.get(identity_id)
        if identity is None:
            raise NotFoundError(f"unknown identity {identity_id!r}")
        return identity

    def find_by_label(self, label):
        return [i for i in self._identities.values() if i.label == label]

    def list_identities(self):
        return [self._identities[k] for k in sorted(self._identities)]

    def template(self, identity_id):
        """Centroid template for an identity."""
        return centroid(self.get(identity_id).embeddings)

    # -- scoring -----------------------------------------------------------
    def _consent_ok(self, identity):
        if self.consent_registry is None or not identity.consent_id:
            return True
        return self.consent_registry.is_active(identity.consent_id)

    def score_against(self, probe, identity, fusion="max"):
        scores = [similarity(probe, emb, self.config.metric)
                  for emb in identity.embeddings]
        return fuse_scores(scores, method=fusion)

    def verify(self, probe, identity_id, threshold=None):
        """1:1 verification against a claimed identity."""
        identity = self.get(identity_id)
        probe_emb = validate_embedding(probe, self.config.embedding_dim)
        thr = self.config.threshold if threshold is None else validate_threshold(threshold)
        if not self._consent_ok(identity):
            result = VerificationResult(identity_id, False, 0.0, 1.0, thr,
                                        "consent revoked or expired")
            self._audit("verify_denied", identity_id, {"reason": result.reason})
            return result
        score = self.score_against(probe_emb, identity)
        dist = distance(probe_emb, self.template(identity_id), self.config.metric)
        matched = score >= thr
        self._audit("verify", identity_id,
                    {"matched": matched, "score": round(score, 6)})
        return VerificationResult(
            identity_id, matched, score, dist, thr,
            "accepted" if matched else "score below threshold")

    def identify(self, probe, top_k=None, threshold=None, include_revoked=False):
        """1:N identification; returns ranked matches (best first)."""
        probe_emb = validate_embedding(probe, self.config.embedding_dim)
        k = self.config.top_k if top_k is None else validate_top_k(top_k)
        thr = self.config.threshold if threshold is None else validate_threshold(threshold)
        scored = []
        searched = 0
        for identity in self._identities.values():
            if not include_revoked and not self._consent_ok(identity):
                continue
            searched += 1
            score = self.score_against(probe_emb, identity)
            dist = distance(probe_emb, self.template(identity.identity_id),
                            self.config.metric)
            scored.append((identity, score, dist))
        scored.sort(key=lambda item: item[1], reverse=True)
        matches = tuple(
            Match(identity.identity_id, identity.label, score, dist, rank=i + 1)
            for i, (identity, score, dist) in enumerate(scored[:k])
        )
        result = IdentificationResult(matches=matches, threshold=thr,
                                      searched=searched)
        self._audit("identify", matches[0].identity_id if matches else "",
                    {"identified": result.identified, "searched": searched})
        return result

    def decide(self, probe, quality=1.0):
        """Identification + policy decision (threshold/margin/quality)."""
        result = self.identify(probe)
        decision = self.policy.decide_identification(list(result.matches), quality)
        decision["result"] = result.to_dict()
        return decision

    # -- introspection / serialization -------------------------------------
    def stats(self):
        templates = sum(i.template_count for i in self._identities.values())
        qualities = [e.quality for i in self._identities.values()
                     for e in i.embeddings]
        return {
            "identities": len(self._identities),
            "templates": templates,
            "avg_templates_per_identity": (templates / len(self._identities)
                                           if self._identities else 0.0),
            "avg_template_quality": (sum(qualities) / len(qualities)
                                     if qualities else 0.0),
            "embedding_dim": self.config.embedding_dim,
            "metric": self.config.metric,
            "threshold": self.config.threshold,
        }

    def to_dict(self):
        return {"config": self.config.to_dict(),
                "identities": [i.to_dict() for i in self.list_identities()]}

    @classmethod
    def from_dict(cls, data, consent_registry=None, audit_log=None):
        config = ToolkitConfig.from_dict(data.get("config", {}))
        gallery = cls(config, consent_registry, audit_log)
        for raw in data.get("identities", []):
            gallery.enroll(Identity.from_dict(raw))
        return gallery
