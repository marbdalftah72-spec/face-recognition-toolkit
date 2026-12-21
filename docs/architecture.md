# Architecture

The toolkit is layered so each subsystem can be studied and tested alone:

1. **Foundations** — `config`, `errors`, `models`, `validation`.
   Typed errors carry stable codes; models reject non-synthetic identities
   and degenerate embeddings at construction time.
2. **Data** — `synthetic` is the only data source. Prototypes are derived
   per identity index from the seed, so datasets are reproducible and
   access order never changes a prototype.
3. **Perception stand-ins** — `geometry`, `detection` (NMS, filtering, a
   connected-component blob detector), `alignment` (closed-form similarity
   transforms via complex least squares, canonical 5-point layout, pose
   proxy). These mirror the interfaces of real detector/aligner stages.
4. **Matching** — `embedding` (metrics, centroid templates, quality),
   `policies` (quality-aware threshold, best-vs-runner-up margin, score
   fusion), `gallery` (enroll / verify 1:1 / identify 1:N with consent
   enforcement), `clustering` (leader + agglomerative, duplicate search).
5. **Assurance** — `evaluation` (FAR/FRR/ROC/AUC/EER/CMC/calibration),
   `privacy` (consent registry, retention, audit log, anonymisation),
   `reporting` (Markdown/HTML/JSON), `storage` (atomic JSON, CSV).
6. **Interfaces** — `pipeline` orchestrates everything; `api` exposes a
   REST-like in-process facade; `cli` exposes argparse subcommands.

## Key decisions

- **Standard library only.** No numpy, no model weights, no downloads.
  Vectors are tuples; the heaviest math is a dot product.
- **Max-fusion scoring.** An identity's score is its best template match,
  robust when several samples are enrolled. `fuse_scores` also supports
  mean/median/weighted fusion for experiments.
- **Consent checked at match time**, not only at enrollment, so revocation
  takes effect immediately.
- **Evaluation uses a throwaway gallery**, so measuring never mutates the
  live gallery or its audit trail beyond the evaluation's own log.
- **Atomic persistence**: JSON is written to a temp sibling and renamed.
