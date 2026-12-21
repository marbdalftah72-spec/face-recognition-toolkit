# Face Recognition Toolkit

A runnable **synthetic-data-only** face recognition research toolkit in
pure Python (standard library only, Python 3.10+). It implements the
architecture of a recognition platform — synthetic data generation, detection
post-processing, landmark alignment, embeddings, a gallery with 1:1
verification and 1:N identification, clustering, biometric evaluation
(FAR/FRR/EER/ROC/CMC), privacy controls (consent, retention, audit),
persistence, reporting, an end-to-end pipeline, an API-like facade and a CLI —
without ever touching a real face, photograph, pretrained model or biometric
database.

> **Scope guardrail.** Every identity is a random unit vector generated
> in-process from a seed. `ToolkitConfig.synthetic_only` cannot be disabled,
> non-synthetic identities are rejected at the model layer, and metadata keys
> such as passwords, phone numbers or document ids are refused. This project
> is for learning, prototyping evaluation methodology, and testing system
> design — not for identifying people.

## Quick start

```bash
cd project45-face-recognition-toolkit
PYTHONPATH=src python3 -m face_toolkit demo
PYTHONPATH=src python3 -m face_toolkit evaluate --identities 30 --pairs 5
PYTHONPATH=src python3 -m face_toolkit scene
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

No installation or third-party packages are required. `pyproject.toml` is
included if you prefer `pip install -e .` (which also installs a
`face-toolkit` console script).

## CLI

| Command | Purpose |
| --- | --- |
| `demo [--identities N]` | Full pipeline: enroll, scene, blobs, batch identify, evaluate |
| `evaluate [--identities N] [--pairs P] [--noise X]` | FAR/FRR/EER/AUC + rank-1/CMC metrics |
| `generate --count N --out data/gallery.json` | Create and persist a synthetic gallery |
| `identify --probe-index I [--gallery PATH] [--top-k K]` | 1:N identification of a synthetic probe |
| `verify --probe-index I --claimed-index C` | 1:1 verification against a claimed identity |
| `scene [--faces N] [--duplicates D]` | Detection + NMS + alignment + pose on a synthetic scene |
| `report --format markdown\|html\|json [--out PATH]` | Gallery + evaluation + privacy report |
| `info` | Version and effective configuration |

Global options: `--seed`, `--threshold`, `--metric {cosine,euclidean,manhattan}`.

## Python API

```python
from face_toolkit import RecognitionPipeline, ToolkitConfig

pipeline = RecognitionPipeline(ToolkitConfig(seed=42, threshold=0.55))
pipeline.enroll_synthetic(n_identities=12, samples=3)

result = pipeline.identify_probe(3)          # 1:N
print(result.best.identity_id, result.best.score, result.identified)

verification = pipeline.verify_probe(3, claimed_id="syn-0003")   # 1:1
print(verification.matched, verification.score)

metrics = pipeline.evaluate(n_identities=20, pairs_per_identity=5)
print(metrics["verification"]["eer"], metrics["identification"]["rank1_accuracy"])

print(pipeline.report())                     # Markdown report
```

### API-like interface

`ToolkitAPI.handle(method, path, payload)` mirrors a small REST API
(status code + JSON-serialisable body) without opening a socket:

```python
from face_toolkit.api import ToolkitAPI

api = ToolkitAPI()
api.handle("POST", "/identities/synthetic", {"count": 10})
status, body = api.handle("POST", "/identify", {"probe_index": 2, "top_k": 3})
status, body = api.handle("GET", "/stats")
```

Routes: `GET /health`, `GET /stats`, `GET|POST /identities`,
`POST /identities/synthetic`, `GET|DELETE /identities/{id}`,
`POST /consent`, `POST /consent/revoke`, `POST /verify`, `POST /identify`,
`POST /evaluate`, `GET /report`, `GET /audit`. See [docs/api.md](docs/api.md).

## Architecture

```
src/face_toolkit/
  config.py       ToolkitConfig (+ synthetic-only guardrail)
  errors.py       typed errors with stable codes
  models.py       BoundingBox, Landmark, FaceDetection, Embedding, Identity, Match...
  validation.py   vectors, labels, metadata (forbidden keys), thresholds
  synthetic.py    deterministic generator: prototypes, samples, scenes, blob images
  geometry.py     IoU, box transforms, landmark geometry
  detection.py    non-maximum suppression, filtering, blob detector
  alignment.py    similarity transforms, canonical alignment, pose proxy
  embedding.py    cosine/euclidean/manhattan, centroid, quality, perturbation
  policies.py     threshold policy (quality-aware), margin rule, score fusion
  gallery.py      enrollment, verify (1:1), identify (1:N), consent enforcement
  clustering.py   leader + agglomerative clustering, duplicate detection
  evaluation.py   FAR/FRR, ROC, AUC, EER, CMC, calibration
  privacy.py      consent registry, retention purge, audit log, anonymisation
  storage.py      atomic JSON persistence, CSV export/import
  reporting.py    Markdown / HTML / JSON reports
  pipeline.py     end-to-end orchestration + demo + evaluation harness
  api.py          REST-like in-process facade
  cli.py          argparse command-line interface
```

Design notes, evaluation methodology and the privacy model are documented in
[docs/](docs/): [architecture](docs/architecture.md),
[synthetic data](docs/synthetic-data.md), [evaluation](docs/evaluation.md),
[privacy](docs/privacy.md), [api](docs/api.md), [cli](docs/cli.md).

## How the synthetic data works

Each synthetic identity owns a random unit **prototype** vector (derived from
`seed` + identity index, so it is stable regardless of access order). Samples
and probes are Gaussian perturbations of the prototype, re-normalised — the
same geometry real embedding systems exploit, with none of the data. Genuine
pairs therefore score high, impostor pairs score near zero, and thresholds,
EER and CMC behave realistically enough to study the methodology. Detections,
landmarks and "images" (bright elliptical blobs on a grid) are generated the
same way, so detection/NMS/alignment code runs end-to-end. Details:
[docs/synthetic-data.md](docs/synthetic-data.md).

## Privacy model (modelled, and enforced)

- Enrollment requires a consent record; revoking it immediately blocks
  verification and removes the identity from identification results.
- Retention policy purges identities older than `retention_days`.
- Every enroll/verify/identify/remove is written to an append-only audit log.
- Identifiers can be pseudonymised (`anonymize_id`), metadata is redacted
  for sensitive keys, and forbidden keys are rejected at enrollment.
- Reports carry a synthetic-data notice; HTML output is fully escaped.

## Tests

96 unit tests (unittest, no dependencies) cover models, embedding math,
geometry, detection, alignment, gallery, privacy, policies, evaluation,
clustering, storage, reporting, pipeline, API and CLI:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
```

## Examples

```bash
PYTHONPATH=src python3 examples/demo.py
```

## Author

Ammar Abdel Fattah (عمار عبد الفتاح) — AI Engineer

## License

MIT — see [LICENSE](LICENSE).


---

## 🖼️ Project Snapshot

![Face Recognition Toolkit cover](https://capsule-render.vercel.app/api?type=waving&color=0:42275a,100:734b6d&height=160&section=header&text=Face%20Recognition%20Toolkit&fontSize=36&fontColor=ffffff&animation=fadeIn)

![Face Recognition Toolkit repository card](https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=face-recognition-toolkit&theme=tokyonight&hide_border=true)

[🌐 Portfolio](https://marbdalftah72-spec.github.io/portfolio/) · [🐙 GitHub Profile](https://github.com/marbdalftah72-spec)
