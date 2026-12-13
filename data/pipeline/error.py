"""Shared exceptions for pipeline source, build, and publication failures."""


class SourceValidationError(RuntimeError):
    """A materialized source is incomplete or inconsistent."""


class DatasetProcessingError(RuntimeError):
    """A validated source cannot be mapped to canonical records."""


class WDSBuildError(RuntimeError):
    """A WDS dataset could not be built from the supplied records."""


class DatasetPublicationError(RuntimeError):
    """A validated dataset could not be published atomically."""
