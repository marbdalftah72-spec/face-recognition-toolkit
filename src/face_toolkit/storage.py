"""Persistence: atomic JSON storage and CSV export.

Writes go to a temporary sibling file and are renamed into place, so a
crash mid-write never leaves a half-written gallery behind.
"""

import csv
import json
import os
import tempfile

from .errors import StorageError
from .gallery import Gallery


def save_json(data, path):
    path = str(path)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp, path)
    except OSError as exc:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise StorageError(f"could not write {path}: {exc}") from exc
    return path


def load_json(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise StorageError(f"file not found: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise StorageError(f"could not read {path}: {exc}") from exc


def save_gallery(gallery, path):
    return save_json(gallery.to_dict(), path)


def load_gallery(path, consent_registry=None, audit_log=None):
    data = load_json(path)
    if not isinstance(data, dict) or "identities" not in data:
        raise StorageError(f"{path} does not contain a gallery")
    return Gallery.from_dict(data, consent_registry, audit_log)


def export_identities_csv(gallery, path):
    rows = []
    for identity in gallery.list_identities():
        rows.append({
            "identity_id": identity.identity_id,
            "label": identity.label,
            "templates": identity.template_count,
            "consent_id": identity.consent_id,
            "synthetic": identity.synthetic,
        })
    return _write_csv(rows, path,
                      ["identity_id", "label", "templates", "consent_id",
                       "synthetic"])


def export_scores_csv(scores, labels, path):
    rows = [{"score": s, "genuine": bool(l)} for s, l in zip(scores, labels)]
    return _write_csv(rows, path, ["score", "genuine"])


def _write_csv(rows, path, fieldnames):
    path = str(path)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    try:
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as exc:
        raise StorageError(f"could not write {path}: {exc}") from exc
    return path


def import_scores_csv(path):
    try:
        with open(path, encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as exc:
        raise StorageError(f"could not read {path}: {exc}") from exc
    scores, labels = [], []
    for row in rows:
        scores.append(float(row["score"]))
        labels.append(str(row["genuine"]).lower() in ("true", "1", "yes"))
    return scores, labels
