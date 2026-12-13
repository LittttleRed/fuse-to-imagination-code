"""Project WDS contract and validation exceptions."""


class WDSValidationError(RuntimeError):
    """A staged or published Project WDS dataset violates its contract."""
