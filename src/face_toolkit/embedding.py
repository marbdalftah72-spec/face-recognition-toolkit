"""Embedding mathematics: distances, centroids, quality, perturbation."""

import math
import random

from .errors import ValidationError
from .models import Embedding
from .validation import check_same_dimension, validate_vector


def _vec(value):
    return value.vector if isinstance(value, Embedding) else tuple(float(v) for v in value)


def normalize(vector):
    vec = validate_vector(_vec(vector))
    norm = math.sqrt(sum(v * v for v in vec))
    return tuple(v / norm for v in vec)


def dot(a, b):
    va, vb = check_same_dimension(a, b)
    return sum(x * y for x, y in zip(va, vb))


def cosine_similarity(a, b):
    va, vb = check_same_dimension(a, b)
    na = math.sqrt(sum(v * v for v in va))
    nb = math.sqrt(sum(v * v for v in vb))
    if na == 0 or nb == 0:
        raise ValidationError("cosine similarity is undefined for zero vectors")
    value = sum(x * y for x, y in zip(va, vb)) / (na * nb)
    return max(-1.0, min(1.0, value))


def euclidean_distance(a, b):
    va, vb = check_same_dimension(a, b)
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(va, vb)))


def manhattan_distance(a, b):
    va, vb = check_same_dimension(a, b)
    return sum(abs(x - y) for x, y in zip(va, vb))


def distance(a, b, metric="cosine"):
    """Distance where smaller means more similar (cosine distance = 1 - sim)."""
    if metric == "cosine":
        return 1.0 - cosine_similarity(a, b)
    if metric == "euclidean":
        return euclidean_distance(a, b)
    if metric == "manhattan":
        return manhattan_distance(a, b)
    raise ValidationError(f"unknown metric {metric!r}")


def similarity(a, b, metric="cosine"):
    """Similarity in roughly [-1, 1] where larger means more similar."""
    if metric == "cosine":
        return cosine_similarity(a, b)
    if metric in ("euclidean", "manhattan"):
        # Map an unbounded distance onto (0, 1] monotonically.
        return 1.0 / (1.0 + distance(a, b, metric))
    raise ValidationError(f"unknown metric {metric!r}")


def centroid(embeddings):
    """Mean template (L2-normalized) of a non-empty embedding collection."""
    vectors = [_vec(e) for e in embeddings]
    if not vectors:
        raise ValidationError("centroid requires at least one embedding")
    dim = len(vectors[0])
    for vec in vectors:
        if len(vec) != dim:
            raise ValidationError("all embeddings must share a dimension")
    mean = [sum(vec[i] for vec in vectors) / len(vectors) for i in range(dim)]
    return Embedding(normalize(mean), source="centroid")


def mean_vector(embeddings):
    vectors = [_vec(e) for e in embeddings]
    if not vectors:
        raise ValidationError("mean requires at least one embedding")
    dim = len(vectors[0])
    return tuple(sum(vec[i] for vec in vectors) / len(vectors) for i in range(dim))


def quality_score(vector):
    """Heuristic quality in [0, 1] from norm balance and component spread.

    A degenerate embedding (one huge component, rest ~0) scores low; a
    well-spread unit vector scores high.  This is a synthetic-data
    heuristic, not an image-quality model.
    """
    vec = validate_vector(_vec(vector))
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0:
        return 0.0
    unit = [v / norm for v in vec]
    # Participation ratio via the L1 norm of a unit vector: 1 for a
    # one-hot (degenerate) vector, sqrt(dim) for a perfectly spread one.
    l1 = sum(abs(v) for v in unit)
    spread_score = (l1 - 1.0) / (math.sqrt(len(unit)) - 1.0) if len(unit) > 1 else 0.0
    spread_score = max(0.0, min(1.0, spread_score))
    norm_score = 1.0 / (1.0 + abs(math.log(norm))) if norm > 0 else 0.0
    return round(0.6 * spread_score + 0.4 * norm_score, 6)


def perturb(vector, noise=0.05, rng=None):
    """Return a noisy copy, modelling a new sample of the same identity."""
    if noise < 0:
        raise ValidationError("noise must be non-negative")
    rng = rng or random.Random()
    vec = _vec(vector)
    noisy = [v + rng.gauss(0.0, noise) for v in vec]
    return Embedding(normalize(noisy), source="perturbed")


def interpolate(a, b, alpha=0.5):
    if not 0.0 <= alpha <= 1.0:
        raise ValidationError("alpha must be within [0, 1]")
    va, vb = check_same_dimension(a, b)
    mixed = [(1 - alpha) * x + alpha * y for x, y in zip(va, vb)]
    return Embedding(normalize(mixed), source="interpolated")


def pairwise_similarities(embeddings, metric="cosine"):
    vectors = list(embeddings)
    return [[similarity(a, b, metric) for b in vectors] for a in vectors]


def nearest_neighbours(probe, candidates, top_k=5, metric="cosine"):
    """candidates: iterable of (key, embedding). Returns sorted (key, score)."""
    scored = [(key, similarity(probe, emb, metric)) for key, emb in candidates]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]
