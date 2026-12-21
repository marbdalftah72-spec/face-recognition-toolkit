# Synthetic data model

## Embeddings

- Each identity `i` owns a **prototype**: a random unit vector in
  `embedding_dim` dimensions (default 16), generated from
  `Random(f"{seed}:proto:{i}")`. Prototypes are stable across runs and
  independent of the order identities are created in.
- A **sample/probe** is `normalize(prototype + N(0, noise))` per component
  (default `noise=0.08`). Genuine cosine scores land around 0.85–0.98;
  impostor scores concentrate near 0 with spread ~1/sqrt(dim).
- Raising `noise` simulates harder capture conditions: genuine scores fall,
  EER rises, and threshold choice starts to matter — exactly the regime
  evaluation methodology needs to be exercised in.
- **Impostor embeddings** are fresh random unit vectors (unknown identities).

## Detections and landmarks

`make_detection` draws a box with face-like aspect ratio and places the five
canonical landmarks (eyes, nose, mouth corners) with small jitter.
`make_scene` adds near-duplicate boxes so non-maximum suppression has real
work to do. `make_blob_image` renders bright elliptical blobs on a noisy
grayscale grid; `BlobDetector` finds them by thresholding +
connected components.

## What this does and does not model

It models the *geometry and statistics* that matching, thresholding and
evaluation code depends on. It does not model image formation, pose,
illumination, ageing, demographic performance differentials, or presentation
attacks — conclusions about real-world accuracy must never be drawn from it.
Its purpose is safe, reproducible development of the surrounding system.
