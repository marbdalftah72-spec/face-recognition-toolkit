"""Typed errors for the Face Recognition Toolkit.

Every public subsystem raises one of these instead of bare ``ValueError``
so callers (CLI, API facade, pipelines) can map failures to stable codes.
"""


class ToolkitError(Exception):
    """Base class for all toolkit errors."""

    code = "toolkit_error"

    def __init__(self, message, *, details=None):
        super().__init__(message)
        self.message = message
        self.details = dict(details or {})

    def to_dict(self):
        return {"error": self.code, "message": self.message, "details": self.details}


class ValidationError(ToolkitError):
    code = "validation_error"


class DimensionMismatchError(ValidationError):
    code = "dimension_mismatch"


class NotFoundError(ToolkitError):
    code = "not_found"


class DuplicateError(ToolkitError):
    code = "duplicate"


class ConsentError(ToolkitError):
    code = "consent_error"


class StorageError(ToolkitError):
    code = "storage_error"


class ConfigurationError(ToolkitError):
    code = "configuration_error"
