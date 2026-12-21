"""Detection post-processing and a blob detector for synthetic images."""

from .errors import ValidationError
from .geometry import iou
from .models import BoundingBox, FaceDetection


def non_max_suppression(detections, iou_threshold=0.45):
    """Keep the highest-confidence box of each overlapping cluster."""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValidationError("iou_threshold must be within [0, 1]")
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept = []
    for det in ordered:
        if all(iou(det.bbox, other.bbox) <= iou_threshold for other in kept):
            kept.append(det)
    return kept


def filter_detections(detections, min_confidence=0.5, min_quality=0.0,
                      min_area=0.0, max_aspect_ratio=None):
    result = []
    for det in detections:
        if det.confidence < min_confidence or det.quality < min_quality:
            continue
        if det.bbox.area < min_area:
            continue
        if max_aspect_ratio is not None:
            ratio = max(det.bbox.aspect_ratio, 1.0 / det.bbox.aspect_ratio)
            if ratio > max_aspect_ratio:
                continue
        result.append(det)
    return result


def sort_detections(detections, by="confidence"):
    keys = {
        "confidence": lambda d: -d.confidence,
        "area": lambda d: -d.bbox.area,
        "left_to_right": lambda d: d.bbox.x,
        "quality": lambda d: -d.quality,
    }
    if by not in keys:
        raise ValidationError(f"unknown sort key {by!r}")
    return sorted(detections, key=keys[by])


class BlobDetector:
    """Finds bright elliptical blobs in a synthetic grayscale grid.

    Connected-component labelling over a thresholded grid; each component
    large enough becomes a detection.  This stands in for a real face
    detector so the whole pipeline can run without photographs.
    """

    def __init__(self, threshold=0.35, min_pixels=20):
        if not 0.0 < threshold < 1.0:
            raise ValidationError("threshold must be within (0, 1)")
        self.threshold = threshold
        self.min_pixels = min_pixels

    def detect(self, image):
        pixels = image["pixels"]
        height = len(pixels)
        width = len(pixels[0]) if height else 0
        visited = [[False] * width for _ in range(height)]
        detections = []
        for y in range(height):
            for x in range(width):
                if visited[y][x] or pixels[y][x] < self.threshold:
                    continue
                component = self._flood(pixels, visited, x, y, width, height)
                if len(component) < self.min_pixels:
                    continue
                xs = [p[0] for p in component]
                ys = [p[1] for p in component]
                peak = max(pixels[py][px] for px, py in component)
                bbox = BoundingBox(min(xs), min(ys),
                                   max(xs) - min(xs) + 1,
                                   max(ys) - min(ys) + 1)
                detections.append(FaceDetection(
                    bbox=bbox, confidence=round(min(0.99, peak), 4),
                    quality=round(min(1.0, len(component) / max(1.0, bbox.area)), 4)))
        return sort_detections(detections)

    def _flood(self, pixels, visited, sx, sy, width, height):
        stack = [(sx, sy)]
        component = []
        while stack:
            x, y = stack.pop()
            if not (0 <= x < width and 0 <= y < height):
                continue
            if visited[y][x] or pixels[y][x] < self.threshold:
                continue
            visited[y][x] = True
            component.append((x, y))
            stack.extend([(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)])
        return component
