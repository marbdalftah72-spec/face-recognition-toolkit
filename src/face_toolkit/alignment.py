"""Landmark alignment via similarity transforms (scale+rotation+shift).

Implemented with complex-number least squares: the optimal similarity
transform mapping source points onto target points has a closed form,
so no matrix library is needed.
"""

import cmath
import math

from .errors import ValidationError
from .geometry import landmark_centroid, landmark_spread
from .models import Landmark

# Canonical 5-point layout in a unit square (synthetic reference).
CANONICAL = (
    Landmark("left_eye", 0.32, 0.38),
    Landmark("right_eye", 0.68, 0.38),
    Landmark("nose", 0.50, 0.55),
    Landmark("mouth_left", 0.38, 0.75),
    Landmark("mouth_right", 0.62, 0.75),
)


def normalize_landmarks(landmarks):
    """Centre landmarks on their centroid and scale to unit spread."""
    points = list(landmarks)
    if len(points) < 2:
        raise ValidationError("at least two landmarks are required")
    cx, cy = landmark_centroid(points)
    spread = landmark_spread(points)
    if spread == 0:
        raise ValidationError("landmarks are degenerate (zero spread)")
    return tuple(Landmark(p.name, (p.x - cx) / spread, (p.y - cy) / spread)
                 for p in points)


def estimate_similarity_transform(source, target):
    """Return (scale, angle_degrees, tx, ty) mapping source -> target."""
    src = list(source)
    dst = list(target)
    if len(src) != len(dst) or len(src) < 2:
        raise ValidationError("source/target need equal length >= 2")
    # Match by name when names are present on both sides.
    dst_by_name = {p.name: p for p in dst}
    if all(p.name in dst_by_name for p in src):
        dst = [dst_by_name[p.name] for p in src]
    sc = landmark_centroid(src)
    dc = landmark_centroid(dst)
    numerator = 0j
    denominator = 0.0
    for s, d in zip(src, dst):
        zs = complex(s.x - sc[0], s.y - sc[1])
        zd = complex(d.x - dc[0], d.y - dc[1])
        numerator += zd * zs.conjugate()
        denominator += abs(zs) ** 2
    if denominator == 0:
        raise ValidationError("source landmarks are degenerate")
    factor = numerator / denominator  # scale * exp(i*angle)
    scale = abs(factor)
    angle = math.degrees(cmath.phase(factor))
    # translation: dc - factor * sc
    shifted = factor * complex(sc[0], sc[1])
    return scale, angle, dc[0] - shifted.real, dc[1] - shifted.imag


def apply_transform(landmarks, transform):
    scale, angle_deg, tx, ty = transform
    factor = scale * cmath.exp(1j * math.radians(angle_deg))
    result = []
    for p in landmarks:
        z = factor * complex(p.x, p.y) + complex(tx, ty)
        result.append(Landmark(p.name, z.real, z.imag))
    return tuple(result)


def align_to_canonical(landmarks):
    transform = estimate_similarity_transform(landmarks, CANONICAL)
    return apply_transform(landmarks, transform), transform


def alignment_error(landmarks, target=CANONICAL):
    aligned, _ = align_to_canonical(landmarks) if target is CANONICAL else (
        apply_transform(landmarks, estimate_similarity_transform(landmarks, target)),
        None)
    by_name = {p.name: p for p in target}
    errors = []
    for p in aligned:
        t = by_name.get(p.name)
        if t is not None:
            errors.append(math.hypot(p.x - t.x, p.y - t.y))
    if not errors:
        raise ValidationError("no landmarks match the target names")
    return sum(errors) / len(errors)


def pose_proxy(landmarks):
    """Crude yaw/pitch proxy from landmark geometry, in degrees.

    Yaw: nose offset from the eye midpoint relative to interocular width.
    Pitch: nose height between eye line and mouth line.
    """
    by_name = {p.name: p for p in landmarks}
    required = {"left_eye", "right_eye", "nose", "mouth_left", "mouth_right"}
    if not required.issubset(by_name):
        raise ValidationError(f"pose proxy needs landmarks {sorted(required)}")
    eye_mid_x = (by_name["left_eye"].x + by_name["right_eye"].x) / 2
    eye_mid_y = (by_name["left_eye"].y + by_name["right_eye"].y) / 2
    mouth_mid_y = (by_name["mouth_left"].y + by_name["mouth_right"].y) / 2
    interocular = abs(by_name["right_eye"].x - by_name["left_eye"].x) or 1e-9
    yaw = math.degrees(math.atan2(by_name["nose"].x - eye_mid_x, interocular))
    span = (mouth_mid_y - eye_mid_y) or 1e-9
    pitch = math.degrees(math.atan2(by_name["nose"].y - eye_mid_y - span / 2, span))
    roll = math.degrees(math.atan2(
        by_name["right_eye"].y - by_name["left_eye"].y,
        by_name["right_eye"].x - by_name["left_eye"].x))
    return {"yaw": round(yaw, 3), "pitch": round(pitch, 3), "roll": round(roll, 3)}
