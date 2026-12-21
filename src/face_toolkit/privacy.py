"""Privacy subsystem: consent registry, retention, audit, redaction.

Even though every identity here is synthetic, the toolkit models the
controls a real deployment would need, so the patterns can be studied
and tested safely: explicit consent before enrollment, revocation that
blocks matching, retention expiry, and an append-only audit trail.
"""

import hashlib
import time
from dataclasses import dataclass, field

from .errors import ConsentError, NotFoundError, ValidationError
from .validation import FORBIDDEN_METADATA_KEYS


@dataclass
class ConsentRecord:
    consent_id: str
    identity_id: str
    granted_at: float = field(default_factory=time.time)
    revoked_at: float = None
    purpose: str = "synthetic-research"
    expires_at: float = None

    @property
    def active(self):
        now = time.time()
        if self.revoked_at is not None:
            return False
        if self.expires_at is not None and now > self.expires_at:
            return False
        return True

    def to_dict(self):
        return {"consent_id": self.consent_id, "identity_id": self.identity_id,
                "granted_at": self.granted_at, "revoked_at": self.revoked_at,
                "purpose": self.purpose, "expires_at": self.expires_at,
                "active": self.active}


class ConsentRegistry:
    def __init__(self):
        self._records = {}

    def grant(self, consent_id, identity_id, purpose="synthetic-research",
              ttl_days=None):
        if not consent_id or not identity_id:
            raise ValidationError("consent_id and identity_id are required")
        expires = time.time() + ttl_days * 86400 if ttl_days else None
        record = ConsentRecord(consent_id, identity_id, purpose=purpose,
                               expires_at=expires)
        self._records[consent_id] = record
        return record

    def revoke(self, consent_id):
        record = self._records.get(consent_id)
        if record is None:
            raise NotFoundError(f"unknown consent {consent_id!r}")
        record.revoked_at = time.time()
        return record

    def get(self, consent_id):
        return self._records.get(consent_id)

    def is_active(self, consent_id):
        record = self._records.get(consent_id)
        return bool(record and record.active)

    def require_active(self, consent_id, identity_id=None):
        record = self._records.get(consent_id)
        if record is None:
            raise ConsentError(f"no consent record {consent_id!r}")
        if identity_id is not None and record.identity_id != identity_id:
            raise ConsentError("consent record belongs to a different identity")
        if not record.active:
            raise ConsentError(f"consent {consent_id!r} is revoked or expired")
        return record

    def list_records(self, active_only=False):
        records = list(self._records.values())
        if active_only:
            records = [r for r in records if r.active]
        return records

    def to_dict(self):
        return {cid: r.to_dict() for cid, r in self._records.items()}


class RetentionPolicy:
    def __init__(self, retention_days=365):
        if retention_days < 1:
            raise ValidationError("retention_days must be >= 1")
        self.retention_days = retention_days

    def is_expired(self, created_at, now=None):
        now = time.time() if now is None else now
        return (now - created_at) > self.retention_days * 86400

    def expired_identities(self, identities, now=None):
        return [i for i in identities if self.is_expired(i.created_at, now)]

    def purge_expired(self, gallery, now=None):
        expired = self.expired_identities(gallery.list_identities(), now)
        for identity in expired:
            gallery.remove(identity.identity_id)
        return [i.identity_id for i in expired]


class AuditLog:
    """Append-only in-memory audit trail with monotonic sequence numbers."""

    def __init__(self):
        self._events = []
        self._seq = 0

    def record(self, action, identity_id="", detail=None):
        self._seq += 1
        event = {"seq": self._seq, "ts": time.time(), "action": str(action),
                 "identity_id": identity_id, "detail": dict(detail or {})}
        self._events.append(event)
        return event

    def events(self, action=None, identity_id=None):
        result = self._events
        if action is not None:
            result = [e for e in result if e["action"] == action]
        if identity_id is not None:
            result = [e for e in result if e["identity_id"] == identity_id]
        return list(result)

    def __len__(self):
        return len(self._events)

    def export(self):
        return list(self._events)


def anonymize_id(identity_id, salt="synthetic-salt"):
    """Stable pseudonym: same input+salt -> same output, not reversible."""
    digest = hashlib.sha256(f"{salt}:{identity_id}".encode("utf-8")).hexdigest()
    return f"anon-{digest[:16]}"


def redact_metadata(metadata):
    return {k: ("[redacted]" if k.lower() in FORBIDDEN_METADATA_KEYS else v)
            for k, v in dict(metadata or {}).items()}


def privacy_summary(registry, audit_log, gallery=None):
    records = registry.list_records()
    summary = {
        "consents_total": len(records),
        "consents_active": sum(1 for r in records if r.active),
        "consents_revoked_or_expired": sum(1 for r in records if not r.active),
        "audit_events": len(audit_log),
    }
    if gallery is not None:
        summary["identities"] = len(gallery)
    return summary
