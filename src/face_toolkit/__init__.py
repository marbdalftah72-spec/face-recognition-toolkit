"""Face Recognition Toolkit — synthetic-data research sandbox.

Subsystems: synthetic generation, detection post-processing, landmark
alignment, embeddings, gallery (verify/identify), clustering,
evaluation (FAR/FRR/EER/CMC), privacy (consent/retention/audit),
persistence, reporting, an end-to-end pipeline, an API-like facade
and a CLI.  Standard library only; no real biometric data anywhere.
"""

__version__ = "1.0.0"

from .config import ToolkitConfig
from .errors import (ConsentError, DuplicateError, NotFoundError, ToolkitError,
                     ValidationError)
from .gallery import Gallery
from .models import (BoundingBox, Embedding, FaceDetection, Identity, Landmark,
                     Match)
from .pipeline import RecognitionPipeline
from .synthetic import SyntheticGenerator

__all__ = [
    "__version__", "ToolkitConfig", "ToolkitError", "ValidationError",
    "NotFoundError", "DuplicateError", "ConsentError", "Gallery",
    "RecognitionPipeline", "SyntheticGenerator", "BoundingBox", "Embedding",
    "FaceDetection", "Identity", "Landmark", "Match",
]
