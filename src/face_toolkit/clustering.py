"""Clustering of synthetic embeddings (deduplication / discovery)."""

from .embedding import centroid, similarity
from .errors import ValidationError


def pairwise_matrix(items, metric="cosine"):
    """items: list of (key, embedding) -> (keys, similarity matrix)."""
    keys = [k for k, _ in items]
    matrix = [[similarity(a, b, metric) for _, b in items] for _, a in items]
    return keys, matrix


def leader_cluster(items, threshold=0.55, metric="cosine"):
    """Greedy leader clustering.

    Each item joins the first cluster whose centroid is similar enough,
    otherwise it seeds a new cluster.  Order-dependent by design (and
    documented as such); use :func:`agglomerative_cluster` for a
    merge-based alternative.
    """
    clusters = []  # list of dict(keys=[...], embeddings=[...])
    for key, emb in items:
        placed = False
        for cluster in clusters:
            center = centroid(cluster["embeddings"])
            if similarity(emb, center, metric) >= threshold:
                cluster["keys"].append(key)
                cluster["embeddings"].append(emb)
                placed = True
                break
        if not placed:
            clusters.append({"keys": [key], "embeddings": [emb]})
    return [{"cluster_id": i, "keys": c["keys"], "size": len(c["keys"])}
            for i, c in enumerate(clusters)]


def agglomerative_cluster(items, threshold=0.55, metric="cosine"):
    """Average-linkage agglomerative clustering stopped at ``threshold``."""
    clusters = [{"keys": [k], "embeddings": [e]} for k, e in items]

    def linkage(a, b):
        scores = [similarity(x, y, metric)
                  for x in a["embeddings"] for y in b["embeddings"]]
        return sum(scores) / len(scores)

    while len(clusters) > 1:
        best = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                score = linkage(clusters[i], clusters[j])
                if best is None or score > best[0]:
                    best = (score, i, j)
        if best is None or best[0] < threshold:
            break
        _, i, j = best
        clusters[i]["keys"].extend(clusters[j]["keys"])
        clusters[i]["embeddings"].extend(clusters[j]["embeddings"])
        del clusters[j]
    return [{"cluster_id": i, "keys": sorted(c["keys"]), "size": len(c["keys"])}
            for i, c in enumerate(clusters)]


def cluster_stats(clusters):
    sizes = [c["size"] for c in clusters]
    return {
        "clusters": len(clusters),
        "items": sum(sizes),
        "singletons": sum(1 for s in sizes if s == 1),
        "largest": max(sizes) if sizes else 0,
        "avg_size": sum(sizes) / len(sizes) if sizes else 0.0,
    }


def find_duplicates(items, threshold=0.9, metric="cosine"):
    """Pairs whose similarity suggests the same synthetic identity twice."""
    if not -1.0 <= threshold <= 1.0:
        raise ValidationError("threshold must be within [-1, 1]")
    duplicates = []
    items = list(items)
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            score = similarity(items[i][1], items[j][1], metric)
            if score >= threshold:
                duplicates.append({"a": items[i][0], "b": items[j][0],
                                   "score": score})
    duplicates.sort(key=lambda d: d["score"], reverse=True)
    return duplicates
