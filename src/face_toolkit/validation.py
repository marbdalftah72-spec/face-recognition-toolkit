"""Input validation helpers shared by every subsystem."""

import math
import re

from .errors import DimensionMismatchError, ValidationError
from .models import BoundingBox, Embedding

_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,63}$")
# Keys that must never be stored, even in free-form metadata.
FORBIDDEN_METADATA_KEYS = {
    "password", "secret", "token", "api_key", "ssn", "passport",
    "national_id", "phone", "email", "address",
}


def validate_vector(vector, expected_dim=None):
    if vector is None:
        raise ValidationError("vector must not be None")
    try:
        values = [float(v) for v in vector]
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"vector must be numeric: {exc}") from exc
    if len(values) < 2:
        raise ValidationError("vector must have at least 2 dimensions")
    if any(not math.isfinite(v) for v in values):
        raise ValidationError("vector values must be finite (no NaN/inf)")
    if all(v == 0.0 for v in values):
        raise ValidationError("vector must not be all zeros")
    if expected_dim is not None and len(values) != expected_dim:
        raise DimensionMismatchError(
            f"expected dimension {expected_dim}, got {len(values)}",
            details={"expected": expected_dim, "actual": len(values)},
        )
    return tuple(values)


def validate_embedding(embedding, expected_dim=None):
    if isinstance(embedding, Embedding):
        validate_vector(embedding.vector, expected_dim)
        return embedding
    return Embedding(validate_vector(embedding, expected_dim))


def check_same_dimension(a, b):
    va = a.vector if isinstance(a, Embedding) else tuple(a)
    vb = b.vector if isinstance(b, Embedding) else tuple(b)
    if len(va) != len(vb):
        raise DimensionMismatchError(
            f"dimension mismatch: {len(va)} vs {len(vb)}",
            details={"left": len(va), "right": len(vb)},
        )
    return va, vb


def validate_label(label):
    if not isinstance(label, str) or not label.strip():
        raise ValidationError("label must be a non-empty string")
    label = label.strip()
    if not _LABEL_RE.match(label):
        raise ValidationError(
            "label may contain letters, digits, spaces, '_', '.', '-' (max 64 chars)"
        )
    return label


def validate_confidence(value, name="confidence"):
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be numeric") from exc
    if not 0.0 <= value <= 1.0:
        raise ValidationError(f"{name} must be within [0, 1], got {value}")
    return value


def validate_threshold(value):
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError("threshold must be numeric") from exc
    if not -1.0 <= value <= 1.0:
        raise ValidationError(f"threshold must be within [-1, 1], got {value}")
    return value


def validate_bbox(bbox, image_width=None, image_height=None):
    if isinstance(bbox, dict):
        bbox = BoundingBox.from_dict(bbox)
    if not isinstance(bbox, BoundingBox):
        raise ValidationError("bbox must be a BoundingBox or mapping")
    if bbox.x < 0 or bbox.y < 0:
        raise ValidationError("bbox origin must be non-negative")
    if image_width is not None and bbox.x2 > image_width:
        raise ValidationError("bbox exceeds image width")
    if image_height is not None and bbox.y2 > image_height:
        raise ValidationError("bbox exceeds image height")
    return bbox


def validate_metadata(metadata):
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise ValidationError("metadata must be a mapping")
    clean = {}
    for key, value in metadata.items():
        key = str(key)
        if key.lower() in FORBIDDEN_METADATA_KEYS:
            raise ValidationError(f"metadata key {key!r} is forbidden in this toolkit")
        if not isinstance(value, (str, int, float, bool)) and value is not None:
            raise ValidationError(f"metadata value for {key!r} must be a scalar")
        clean[key] = value
    return clean


def validate_top_k(top_k):
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValidationError("top_k must be a positive integer")
    return top_k


def validate_scores_labels(scores, labels):
    scores = [float(s) for s in scores]
    labels = [bool(l) for l in labels]
    if len(scores) != len(labels):
        raise ValidationError("scores and labels must have equal length")
    if not scores:
        raise ValidationError("at least one score/label pair is required")
    if any(not math.isfinite(s) for s in scores):
        raise ValidationError("scores must be finite")
    return scores, labels
