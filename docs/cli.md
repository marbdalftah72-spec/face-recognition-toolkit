# CLI reference

Run from the project root with `PYTHONPATH=src python3 -m face_toolkit ...`
(or `face-toolkit ...` after `pip install -e .`).

Global options (before the subcommand): `--seed N` (default 42),
`--threshold X` (default 0.55), `--metric cosine|euclidean|manhattan`,
`--version`.

```bash
# Full demo: enroll 12 synthetic identities, scene, blobs, batch ID, metrics
PYTHONPATH=src python3 -m face_toolkit demo --identities 12

# Evaluation under harder conditions
PYTHONPATH=src python3 -m face_toolkit --seed 7 evaluate --identities 40 --pairs 10 --noise 0.15

# Persist a gallery, then identify against the saved file
PYTHONPATH=src python3 -m face_toolkit generate --count 20 --out data/gallery.json
PYTHONPATH=src python3 -m face_toolkit identify --probe-index 5 --gallery data/gallery.json --top-k 3

# 1:1 verification (genuine, then impostor claim)
PYTHONPATH=src python3 -m face_toolkit verify --probe-index 5 --claimed-index 5
PYTHONPATH=src python3 -m face_toolkit verify --probe-index 5 --claimed-index 6

# Detection/alignment scene and reports
PYTHONPATH=src python3 -m face_toolkit scene --faces 4 --duplicates 3
PYTHONPATH=src python3 -m face_toolkit report --format html --out report.html
PYTHONPATH=src python3 -m face_toolkit report --format json
PYTHONPATH=src python3 -m face_toolkit info
```

All commands print JSON (except `report --format markdown|html`) and exit
non-zero with a typed error object on failure. Note that a saved gallery
stores embeddings and consent ids; loading it without the consent registry
skips consent re-checks, which is why `identify --gallery` is a demo path —
the pipeline/API keep the registry attached.
