"""Deterministic synthetic data generation.

This is the ONLY data source in the toolkit.  Identities are random unit
vectors ("prototypes"); samples are noisy perturbations of a prototype.
No image of a real person is ever read, and no pretrained model is used.
Given the same seed, every dataset is bit-for-bit reproducible, which is
what makes the evaluation subsystem meaningful in tests and demos.
"""

import random

from .embedding import normalize, perturb, quality_score
from .errors import ValidationError
from .models import BoundingBox, Embedding, FaceDetection, Identity, Landmark

LANDMARK_NAMES = ("left_eye", "right_eye", "nose", "mouth_left", "mouth_right")


class SyntheticGenerator:
    def __init__(self, seed=42, embedding_dim=16):
        if embedding_dim < 2:
            raise ValidationError("embedding_dim must be >= 2")
        self.seed = seed
        self.embedding_dim = embedding_dim
        self.rng = random.Random(seed)
        self._prototypes = {}

    # -- prototypes ------------------------------------------------------
    def prototype(self, identity_index):
        """Stable prototype vector for a synthetic identity index."""
        if identity_index not in self._prototypes:
            # Derive from a per-identity RNG so order of access never
            # changes a prototype (important for reproducible splits).
            rng = random.Random(f"{self.seed}:proto:{identity_index}")
            raw = [rng.gauss(0.0, 1.0) for _ in range(self.embedding_dim)]
            self._prototypes[identity_index] = normalize(raw)
        return self._prototypes[identity_index]

    def sample_embedding(self, identity_index, noise=0.08):
        emb = perturb(self.prototype(identity_index), noise=noise, rng=self.rng)
        return Embedding(emb.vector, quality=quality_score(emb.vector),
                         source="synthetic")

    def impostor_embedding(self):
        raw = [self.rng.gauss(0.0, 1.0) for _ in range(self.embedding_dim)]
        vec = normalize(raw)
        return Embedding(vec, quality=quality_score(vec), source="synthetic-impostor")

    # -- identities / datasets -------------------------------------------
    def make_identity(self, identity_index, samples=3, noise=0.08,
                      consent_id=None):
        label = f"synthetic-{identity_index:04d}"
        return Identity(
            identity_id=f"syn-{identity_index:04d}",
            label=label,
            embeddings=[self.sample_embedding(identity_index, noise)
                        for _ in range(samples)],
            consent_id=consent_id or f"consent-{identity_index:04d}",
            metadata={"synthetic": True, "index": identity_index},
        )

    def make_dataset(self, n_identities=10, samples_per_identity=3, noise=0.08):
        if n_identities < 1 or samples_per_identity < 1:
            raise ValidationError("dataset sizes must be positive")
        return [self.make_identity(i, samples_per_identity, noise)
                for i in range(n_identities)]

    def make_probe(self, identity_index, noise=0.08):
        return self.sample_embedding(identity_index, noise)

    def make_verification_pairs(self, n_identities=20, pairs_per_identity=5,
                                noise=0.08):
        """Return (scores-ready) genuine/impostor probe pairs.

        Each item: dict(probe=Embedding, claimed_index=int, genuine=bool).
        Half genuine, half impostor claims, shuffled deterministically.
        """
        pairs = []
        for idx in range(n_identities):
            for _ in range(pairs_per_identity):
                pairs.append({"probe": self.make_probe(idx, noise),
                              "claimed_index": idx, "genuine": True})
                other = (idx + 1 + self.rng.randrange(max(1, n_identities - 1))) % n_identities
                pairs.append({"probe": self.make_probe(idx, noise),
                              "claimed_index": other, "genuine": False})
        self.rng.shuffle(pairs)
        return pairs

    # -- detections / landmarks ------------------------------------------
    def make_landmarks(self, bbox):
        cx, cy = bbox.center
        w, h = bbox.width, bbox.height
        offsets = {
            "left_eye": (-0.18, -0.12), "right_eye": (0.18, -0.12),
            "nose": (0.0, 0.05),
            "mouth_left": (-0.12, 0.25), "mouth_right": (0.12, 0.25),
        }
        landmarks = []
        for name in LANDMARK_NAMES:
            ox, oy = offsets[name]
            jitter_x = self.rng.gauss(0, w * 0.01)
            jitter_y = self.rng.gauss(0, h * 0.01)
            landmarks.append(Landmark(name, cx + ox * w + jitter_x,
                                      cy + oy * h + jitter_y))
        return tuple(landmarks)

    def make_detection(self, image_width=640, image_height=480, confidence=None):
        w = self.rng.uniform(60, 160)
        h = w * self.rng.uniform(1.1, 1.35)
        x = self.rng.uniform(0, max(1.0, image_width - w))
        y = self.rng.uniform(0, max(1.0, image_height - h))
        bbox = BoundingBox(x, y, w, h)
        conf = confidence if confidence is not None else self.rng.uniform(0.7, 0.99)
        return FaceDetection(bbox=bbox, confidence=conf,
                             landmarks=self.make_landmarks(bbox),
                             quality=round(self.rng.uniform(0.6, 1.0), 4))

    def make_scene(self, n_faces=3, image_width=640, image_height=480,
                   duplicates=0):
        """A synthetic scene: detections plus optional near-duplicates
        (the raw material non-maximum suppression is exercised on)."""
        detections = [self.make_detection(image_width, image_height)
                      for _ in range(n_faces)]
        for _ in range(duplicates):
            if not detections:
                break
            base = self.rng.choice(detections)
            shifted = BoundingBox(base.bbox.x + self.rng.uniform(-4, 4),
                                  base.bbox.y + self.rng.uniform(-4, 4),
                                  base.bbox.width, base.bbox.height)
            detections.append(FaceDetection(
                bbox=shifted,
                confidence=max(0.05, base.confidence - self.rng.uniform(0.02, 0.2)),
                landmarks=self.make_landmarks(shifted),
                quality=base.quality))
        return detections

    # -- synthetic "image" ------------------------------------------------
    def make_blob_image(self, width=64, height=64, n_blobs=2):
        """A grayscale grid with bright elliptical blobs (fake 'faces').

        Lets the detector subsystem run end-to-end on pixel-like data
        without any real photograph.
        """
        if width < 8 or height < 8:
            raise ValidationError("image must be at least 8x8")
        pixels = [[self.rng.uniform(0, 0.05) for _ in range(width)]
                  for _ in range(height)]
        blobs = []
        for _ in range(n_blobs):
            cx = self.rng.uniform(width * 0.25, width * 0.75)
            cy = self.rng.uniform(height * 0.25, height * 0.75)
            rx = self.rng.uniform(width * 0.08, width * 0.16)
            ry = rx * 1.25
            blobs.append((cx, cy, rx, ry))
            for yy in range(height):
                for xx in range(width):
                    d = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
                    if d < 1.0:
                        pixels[yy][xx] = min(1.0, pixels[yy][xx] + (1.0 - d))
        return {"width": width, "height": height, "pixels": pixels,
                "blobs": blobs}
