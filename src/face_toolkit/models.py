"""Core data models.

All identifiers in this toolkit refer to *synthetic* identities generated
in-process.  There is deliberately no field for a real person's name,
document number or image path.
"""

import math
import time
import uuid
from dataclasses import dataclass, field

from .errors import ValidationError


def new_id(prefix="syn"):
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


@dataclass(frozen=True)
class BoundingBox:
    x: float
    y: float
    width: float
    height: float

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise ValidationError("bounding box width/height must be positive")
        for name in ("x", "y", "width", "height"):
            if not math.isfinite(getattr(self, name)):
                raise ValidationError(f"bounding box {name} must be finite")

    @property
    def x2(self):
        return self.x + self.width

    @property
    def y2(self):
        return self.y + self.height

    @property
    def area(self):
        return self.width * self.height

    @property
    def center(self):
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)

    @property
    def aspect_ratio(self):
        return self.width / self.height

    def contains_point(self, px, py):
        return self.x <= px <= self.x2 and self.y <= py <= self.y2

    def to_dict(self):
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}

    @classmethod
    def from_dict(cls, data):
        return cls(float(data["x"]), float(data["y"]),
                   float(data["width"]), float(data["height"]))


@dataclass(frozen=True)
class Landmark:
    name: str
    x: float
    y: float

    def to_dict(self):
        return {"name": self.name, "x": self.x, "y": self.y}

    @classmethod
    def from_dict(cls, data):
        return cls(str(data["name"]), float(data["x"]), float(data["y"]))


@dataclass(frozen=True)
class FaceDetection:
    bbox: BoundingBox
    confidence: float
    landmarks: tuple = ()
    quality: float = 1.0
    detection_id: str = field(default_factory=lambda: new_id("det"))

    def __post_init__(self):
        if not 0.0 <= self.confidence <= 1.0:
            raise ValidationError("confidence must be within [0, 1]")
        if not 0.0 <= self.quality <= 1.0:
            raise ValidationError("quality must be within [0, 1]")
        object.__setattr__(self, "landmarks", tuple(self.landmarks))

    def landmark(self, name):
        for lm in self.landmarks:
            if lm.name == name:
                return lm
        return None

    def to_dict(self):
        return {
            "detection_id": self.detection_id,
            "bbox": self.bbox.to_dict(),
            "confidence": self.confidence,
            "quality": self.quality,
            "landmarks": [lm.to_dict() for lm in self.landmarks],
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            bbox=BoundingBox.from_dict(data["bbox"]),
            confidence=float(data["confidence"]),
            landmarks=tuple(Landmark.from_dict(lm) for lm in data.get("landmarks", [])),
            quality=float(data.get("quality", 1.0)),
            detection_id=str(data.get("detection_id") or new_id("det")),
        )


@dataclass(frozen=True)
class Embedding:
    vector: tuple
    quality: float = 1.0
    source: str = "synthetic"

    def __post_init__(self):
        vec = tuple(float(v) for v in self.vector)
        if len(vec) < 2:
            raise ValidationError("embedding must have at least 2 dimensions")
        if any(not math.isfinite(v) for v in vec):
            raise ValidationError("embedding values must be finite")
        if all(v == 0.0 for v in vec):
            raise ValidationError("embedding must not be the zero vector")
        if not 0.0 <= self.quality <= 1.0:
            raise ValidationError("embedding quality must be within [0, 1]")
        object.__setattr__(self, "vector", vec)

    @property
    def dim(self):
        return len(self.vector)

    @property
    def norm(self):
        return math.sqrt(sum(v * v for v in self.vector))

    def normalized(self):
        n = self.norm
        return Embedding(tuple(v / n for v in self.vector),
                         quality=self.quality, source=self.source)

    def to_dict(self):
        return {"vector": list(self.vector), "quality": self.quality,
                "source": self.source}

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, (list, tuple)):
            return cls(tuple(data))
        return cls(tuple(data["vector"]), quality=float(data.get("quality", 1.0)),
                   source=str(data.get("source", "synthetic")))


@dataclass
class Identity:
    identity_id: str
    label: str
    embeddings: list = field(default_factory=list)
    consent_id: str = ""
    metadata: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    synthetic: bool = True

    def __post_init__(self):
        if not self.identity_id:
            raise ValidationError("identity_id must not be empty")
        if not self.label:
            raise ValidationError("label must not be empty")
        if not self.synthetic:
            raise ValidationError("only synthetic identities are supported")
        self.embeddings = [
            e if isinstance(e, Embedding) else Embedding.from_dict(e)
            for e in self.embeddings
        ]

    @property
    def template_count(self):
        return len(self.embeddings)

    def add_embedding(self, embedding):
        if not isinstance(embedding, Embedding):
            embedding = Embedding.from_dict(embedding)
        if self.embeddings and embedding.dim != self.embeddings[0].dim:
            raise ValidationError("embedding dimension does not match identity")
        self.embeddings.append(embedding)
        return embedding

    def to_dict(self):
        return {
            "identity_id": self.identity_id,
            "label": self.label,
            "embeddings": [e.to_dict() for e in self.embeddings],
            "consent_id": self.consent_id,
            "metadata": dict(self.metadata),
            "created_at": self.created_at,
            "synthetic": self.synthetic,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            identity_id=str(data["identity_id"]),
            label=str(data["label"]),
            embeddings=[Embedding.from_dict(e) for e in data.get("embeddings", [])],
            consent_id=str(data.get("consent_id", "")),
            metadata=dict(data.get("metadata", {})),
            created_at=float(data.get("created_at", time.time())),
            synthetic=bool(data.get("synthetic", True)),
        )


@dataclass(frozen=True)
class Match:
    identity_id: str
    label: str
    score: float
    distance: float
    rank: int = 1

    def to_dict(self):
        return {"identity_id": self.identity_id, "label": self.label,
                "score": self.score, "distance": self.distance, "rank": self.rank}


@dataclass(frozen=True)
class VerificationResult:
    identity_id: str
    matched: bool
    score: float
    distance: float
    threshold: float
    reason: str = ""

    def to_dict(self):
        return {"identity_id": self.identity_id, "matched": self.matched,
                "score": self.score, "distance": self.distance,
                "threshold": self.threshold, "reason": self.reason}


@dataclass(frozen=True)
class IdentificationResult:
    matches: tuple = ()
    threshold: float = 0.55
    searched: int = 0

    @property
    def best(self):
        return self.matches[0] if self.matches else None

    @property
    def identified(self):
        return bool(self.matches) and self.matches[0].score >= self.threshold

    def to_dict(self):
        return {"matches": [m.to_dict() for m in self.matches],
                "threshold": self.threshold, "searched": self.searched,
                "identified": self.identified}
