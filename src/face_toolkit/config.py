"""Configuration for the toolkit.

The defaults are tuned for the synthetic embedding space produced by
:mod:`face_toolkit.synthetic` (16-dimensional unit vectors).  Nothing here
loads a real biometric model; the toolkit never touches real faces.
"""

from dataclasses import dataclass, field, asdict

from .errors import ConfigurationError

SUPPORTED_METRICS = ("cosine", "euclidean", "manhattan")


@dataclass
class ToolkitConfig:
    """Runtime configuration shared by gallery, pipeline and API."""

    embedding_dim: int = 16
    metric: str = "cosine"
    threshold: float = 0.55
    top_k: int = 5
    min_quality: float = 0.35
    min_detection_confidence: float = 0.5
    nms_iou_threshold: float = 0.45
    retention_days: int = 365
    require_consent: bool = True
    synthetic_only: bool = True
    seed: int = 42
    extra: dict = field(default_factory=dict)

    def validate(self):
        if not isinstance(self.embedding_dim, int) or self.embedding_dim < 2:
            raise ConfigurationError("embedding_dim must be an integer >= 2")
        if self.metric not in SUPPORTED_METRICS:
            raise ConfigurationError(
                f"metric must be one of {SUPPORTED_METRICS}, got {self.metric!r}"
            )
        if not -1.0 <= self.threshold <= 1.0:
            raise ConfigurationError("threshold must be within [-1, 1]")
        if not isinstance(self.top_k, int) or self.top_k < 1:
            raise ConfigurationError("top_k must be a positive integer")
        for name in ("min_quality", "min_detection_confidence", "nms_iou_threshold"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ConfigurationError(f"{name} must be within [0, 1]")
        if self.retention_days < 1:
            raise ConfigurationError("retention_days must be >= 1")
        if not self.synthetic_only:
            # Hard guardrail: this toolkit is a research/education sandbox.
            raise ConfigurationError(
                "synthetic_only cannot be disabled: this toolkit must not be "
                "used on real biometric data"
            )
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ConfigurationError("config must be a mapping")
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ConfigurationError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data).validate()

    def with_overrides(self, **overrides):
        data = self.to_dict()
        data.update(overrides)
        return ToolkitConfig.from_dict(data)
