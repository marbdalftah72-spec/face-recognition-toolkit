"""Bounding-box and landmark geometry."""

import math

from .errors import ValidationError
from .models import BoundingBox, Landmark


def intersection_area(a, b):
    x = max(0.0, min(a.x2, b.x2) - max(a.x, b.x))
    y = max(0.0, min(a.y2, b.y2) - max(a.y, b.y))
    return x * y


def union_area(a, b):
    return a.area + b.area - intersection_area(a, b)


def iou(a, b):
    union = union_area(a, b)
    return intersection_area(a, b) / union if union else 0.0


def expand_bbox(bbox, ratio=0.1):
    if ratio < 0:
        raise ValidationError("ratio must be non-negative")
    dx, dy = bbox.width * ratio, bbox.height * ratio
    return BoundingBox(bbox.x - dx, bbox.y - dy,
                       bbox.width + 2 * dx, bbox.height + 2 * dy)


def clip_bbox(bbox, image_width, image_height):
    x = max(0.0, min(bbox.x, image_width - 1))
    y = max(0.0, min(bbox.y, image_height - 1))
    x2 = max(x + 1.0, min(bbox.x2, float(image_width)))
    y2 = max(y + 1.0, min(bbox.y2, float(image_height)))
    return BoundingBox(x, y, x2 - x, y2 - y)


def scale_bbox(bbox, factor):
    if factor <= 0:
        raise ValidationError("factor must be positive")
    cx, cy = bbox.center
    w, h = bbox.width * factor, bbox.height * factor
    return BoundingBox(cx - w / 2, cy - h / 2, w, h)


def landmark_centroid(landmarks):
    points = list(landmarks)
    if not points:
        raise ValidationError("at least one landmark is required")
    return (sum(p.x for p in points) / len(points),
            sum(p.y for p in points) / len(points))


def landmark_spread(landmarks):
    """Mean distance of landmarks from their centroid (a size proxy)."""
    points = list(landmarks)
    if not points:
        raise ValidationError("at least one landmark is required")
    cx, cy = landmark_centroid(points)
    return sum(math.hypot(p.x - cx, p.y - cy) for p in points) / len(points)


def interocular_distance(landmarks):
    by_name = {lm.name: lm for lm in landmarks}
    if "left_eye" not in by_name or "right_eye" not in by_name:
        raise ValidationError("left_eye and right_eye landmarks are required")
    a, b = by_name["left_eye"], by_name["right_eye"]
    return math.hypot(a.x - b.x, a.y - b.y)


def landmark_bounds(landmarks):
    points = list(landmarks)
    if not points:
        raise ValidationError("at least one landmark is required")
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    return BoundingBox(min(xs), min(ys),
                       max(max(xs) - min(xs), 1e-9),
                       max(max(ys) - min(ys), 1e-9))


def translate_landmarks(landmarks, dx, dy):
    return tuple(Landmark(lm.name, lm.x + dx, lm.y + dy) for lm in landmarks)
