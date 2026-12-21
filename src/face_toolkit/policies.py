"""Decision policies: thresholds, quality gates, score fusion."""

from dataclasses import dataclass

from .errors import ValidationError
from .validation import validate_threshold


@dataclass
class ThresholdPolicy:
    """Maps a similarity score (and probe quality) to accept/reject.

    Low-quality probes must clear a higher bar: the effective threshold
    rises linearly as quality falls below ``quality_reference``.
    """

    base_threshold: float = 0.55
    quality_reference: float = 0.8
    quality_penalty: float = 0.15
    margin: float = 0.0  # extra gap required over the runner-up (1:N)

    def __post_init__(self):
        validate_threshold(self.base_threshold)
        if not 0.0 <= self.quality_reference <= 1.0:
            raise ValidationError("quality_reference must be within [0, 1]")
        if self.quality_penalty < 0 or self.margin < 0:
            raise ValidationError("quality_penalty and margin must be >= 0")

    def effective_threshold(self, quality=1.0):
        if not 0.0 <= quality <= 1.0:
            raise ValidationError("quality must be within [0, 1]")
        shortfall = max(0.0, self.quality_reference - quality)
        return min(1.0, self.base_threshold + self.quality_penalty * shortfall)

    def decide(self, score, quality=1.0):
        threshold = self.effective_threshold(quality)
        return {"accepted": score >= threshold, "score": score,
                "threshold": threshold, "quality": quality}

    def decide_identification(self, matches, quality=1.0):
        """1:N decision including a best-vs-runner-up margin rule."""
        threshold = self.effective_threshold(quality)
        if not matches:
            return {"accepted": False, "reason": "empty gallery",
                    "threshold": threshold}
        best = matches[0]
        if best.score < threshold:
            return {"accepted": False, "reason": "below threshold",
                    "threshold": threshold, "best": best.to_dict()}
        if len(matches) > 1 and (best.score - matches[1].score) < self.margin:
            return {"accepted": False, "reason": "insufficient margin",
                    "threshold": threshold, "best": best.to_dict()}
        return {"accepted": True, "reason": "accepted",
                "threshold": threshold, "best": best.to_dict()}


def fuse_scores(scores, weights=None, method="mean"):
    """Combine scores from several templates/models into one score."""
    scores = [float(s) for s in scores]
    if not scores:
        raise ValidationError("at least one score is required")
    if method == "max":
        return max(scores)
    if method == "min":
        return min(scores)
    if method == "mean":
        if weights is None:
            return sum(scores) / len(scores)
        weights = [float(w) for w in weights]
        if len(weights) != len(scores) or sum(weights) <= 0:
            raise ValidationError("weights must match scores and sum > 0")
        return sum(s * w for s, w in zip(scores, weights)) / sum(weights)
    if method == "median":
        ordered = sorted(scores)
        mid = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[mid]
        return (ordered[mid - 1] + ordered[mid]) / 2
    raise ValidationError(f"unknown fusion method {method!r}")


def quality_gate(quality, min_quality=0.35):
    if not 0.0 <= quality <= 1.0:
        raise ValidationError("quality must be within [0, 1]")
    return {"passed": quality >= min_quality, "quality": quality,
            "min_quality": min_quality,
            "reason": "ok" if quality >= min_quality else "probe quality too low"}
