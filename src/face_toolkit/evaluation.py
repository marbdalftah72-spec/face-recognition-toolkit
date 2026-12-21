"""Evaluation: verification (FAR/FRR/EER/ROC) and identification (CMC).

Terminology follows the biometrics literature:
- FAR / FMR: impostor pairs wrongly accepted.
- FRR / FNMR: genuine pairs wrongly rejected.
- EER: threshold where FAR ~= FRR.
- CMC: fraction of probes whose true identity appears within rank k.
"""

from .errors import ValidationError
from .validation import validate_scores_labels


def confusion_at_threshold(scores, labels, threshold):
    scores, labels = validate_scores_labels(scores, labels)
    tp = sum(1 for s, l in zip(scores, labels) if l and s >= threshold)
    fn = sum(1 for s, l in zip(scores, labels) if l and s < threshold)
    fp = sum(1 for s, l in zip(scores, labels) if not l and s >= threshold)
    tn = sum(1 for s, l in zip(scores, labels) if not l and s < threshold)
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "threshold": threshold}


def far_frr(scores, labels, threshold):
    c = confusion_at_threshold(scores, labels, threshold)
    far = c["fp"] / (c["fp"] + c["tn"]) if (c["fp"] + c["tn"]) else 0.0
    frr = c["fn"] / (c["fn"] + c["tp"]) if (c["fn"] + c["tp"]) else 0.0
    return {"far": far, "frr": frr, "threshold": threshold, **c}


def accuracy_at_threshold(scores, labels, threshold):
    c = confusion_at_threshold(scores, labels, threshold)
    total = c["tp"] + c["fn"] + c["fp"] + c["tn"]
    return (c["tp"] + c["tn"]) / total if total else 0.0


def roc_curve(scores, labels, points=21):
    """ROC sampled at evenly spaced thresholds across the score range."""
    scores, labels = validate_scores_labels(scores, labels)
    if points < 2:
        raise ValidationError("points must be >= 2")
    lo, hi = min(scores), max(scores)
    if lo == hi:
        hi = lo + 1e-9
    curve = []
    for i in range(points):
        threshold = lo + (hi - lo) * i / (points - 1)
        rates = far_frr(scores, labels, threshold)
        curve.append({"threshold": threshold, "far": rates["far"],
                      "frr": rates["frr"], "tar": 1.0 - rates["frr"]})
    return curve


def auc(scores, labels):
    """Area under the ROC curve via the Mann-Whitney U statistic.

    AUC = P(genuine score > impostor score) + 0.5 * P(tie), which is
    exact for the empirical ROC and avoids sampling artefacts.
    """
    scores, labels = validate_scores_labels(scores, labels)
    genuine = [s for s, l in zip(scores, labels) if l]
    impostor = [s for s, l in zip(scores, labels) if not l]
    if not genuine or not impostor:
        raise ValidationError("AUC needs both genuine and impostor pairs")
    wins = 0.0
    for g in genuine:
        for i in impostor:
            if g > i:
                wins += 1.0
            elif g == i:
                wins += 0.5
    return wins / (len(genuine) * len(impostor))


def eer(scores, labels):
    """Equal error rate: threshold minimising |FAR - FRR|."""
    scores, labels = validate_scores_labels(scores, labels)
    candidates = sorted(set(scores))
    # Also probe midpoints so the crossing is not missed between scores.
    probes = candidates + [(a + b) / 2 for a, b in zip(candidates, candidates[1:])]
    best = None
    for threshold in probes:
        rates = far_frr(scores, labels, threshold)
        gap = abs(rates["far"] - rates["frr"])
        if best is None or gap < best[0]:
            best = (gap, threshold, rates)
    _, threshold, rates = best
    return {"eer": (rates["far"] + rates["frr"]) / 2,
            "threshold": threshold, "far": rates["far"], "frr": rates["frr"]}


def threshold_for_far(scores, labels, target_far):
    """Lowest threshold whose FAR does not exceed ``target_far``."""
    if not 0.0 <= target_far <= 1.0:
        raise ValidationError("target_far must be within [0, 1]")
    scores, labels = validate_scores_labels(scores, labels)
    for threshold in sorted(set(scores)):
        if far_frr(scores, labels, threshold)["far"] <= target_far:
            return threshold
    return max(scores) + 1e-9


def evaluate_verification(scores, labels, threshold=0.55):
    scores, labels = validate_scores_labels(scores, labels)
    rates = far_frr(scores, labels, threshold)
    eer_result = eer(scores, labels)
    genuine = [s for s, l in zip(scores, labels) if l]
    impostor = [s for s, l in zip(scores, labels) if not l]
    return {
        "pairs": len(scores),
        "genuine_pairs": len(genuine),
        "impostor_pairs": len(impostor),
        "threshold": threshold,
        "far": rates["far"], "frr": rates["frr"],
        "accuracy": accuracy_at_threshold(scores, labels, threshold),
        "eer": eer_result["eer"], "eer_threshold": eer_result["threshold"],
        "auc": auc(scores, labels),
        "mean_genuine_score": sum(genuine) / len(genuine) if genuine else 0.0,
        "mean_impostor_score": sum(impostor) / len(impostor) if impostor else 0.0,
        "confusion": {k: rates[k] for k in ("tp", "fn", "fp", "tn")},
    }


def cmc_curve(ranks, max_rank=10):
    """ranks: 1-based rank of the true identity, or None if not found."""
    ranks = list(ranks)
    if not ranks:
        raise ValidationError("at least one rank is required")
    curve = []
    for k in range(1, max_rank + 1):
        hits = sum(1 for r in ranks if r is not None and r <= k)
        curve.append({"rank": k, "cmc": hits / len(ranks)})
    return curve


def rank_accuracy(ranks, k=1):
    ranks = list(ranks)
    if not ranks:
        raise ValidationError("at least one rank is required")
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def evaluate_identification(ranks, max_rank=10):
    ranks = list(ranks)
    return {
        "probes": len(ranks),
        "rank1_accuracy": rank_accuracy(ranks, 1),
        "rank5_accuracy": rank_accuracy(ranks, 5),
        "not_found": sum(1 for r in ranks if r is None),
        "cmc": cmc_curve(ranks, max_rank),
    }


def calibration_bins(scores, labels, bins=5):
    """Observed genuine rate per score bin (score calibration check)."""
    scores, labels = validate_scores_labels(scores, labels)
    if bins < 1:
        raise ValidationError("bins must be >= 1")
    lo, hi = min(scores), max(scores)
    width = (hi - lo) / bins if hi > lo else 1.0
    result = []
    for i in range(bins):
        start, end = lo + i * width, lo + (i + 1) * width
        members = [(s, l) for s, l in zip(scores, labels)
                   if start <= s < end or (i == bins - 1 and s == end)]
        result.append({
            "bin": i, "range": [start, end], "count": len(members),
            "genuine_rate": (sum(1 for _, l in members if l) / len(members)
                             if members else 0.0),
            "mean_score": (sum(s for s, _ in members) / len(members)
                           if members else 0.0),
        })
    return result
