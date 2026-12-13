"""Provider-independent failure contracts for record-level recovery."""

from __future__ import annotations


class ProviderCallError(RuntimeError):
    """Retain safe diagnostics for one failed external-provider call."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        operation: str,
        attempts: int,
        http_status: int | None = None,
        request_id: str | None = None,
    ) -> None:
        """Retain safe diagnostics for typed record-level failure handling."""

        super().__init__(message)
        if not isinstance(message, str) or not message:
            raise ValueError("message must not be empty")
        if not isinstance(provider, str) or not provider:
            raise ValueError("provider must not be empty")
        if not isinstance(operation, str) or not operation:
            raise ValueError("operation must not be empty")
        if type(attempts) is not int or attempts < 1:
            raise ValueError("attempts must be a positive integer")
        if http_status is not None and (
            type(http_status) is not int or not 100 <= http_status <= 599
        ):
            raise ValueError("http_status must be an HTTP status code when provided")
        if request_id is not None and (
            not isinstance(request_id, str) or not request_id
        ):
            raise ValueError("request_id must be non-empty when provided")
        self.provider = provider
        self.operation = operation
        self.attempts = attempts
        self.http_status = http_status
        self.request_id = request_id

    def to_dict(self) -> dict[str, object]:
        """Return safe diagnostics without exception text or request content."""

        value: dict[str, object] = {
            "error_type": type(self).__name__,
            "provider": self.provider,
            "operation": self.operation,
            "attempts": self.attempts,
        }
        if self.http_status is not None:
            value["http_status"] = self.http_status
        if self.request_id is not None:
            value["request_id"] = self.request_id
        return value


class ProviderTransportExhaustedError(ProviderCallError):
    """Report exhaustion of retries for one otherwise valid logical call."""


class ProviderContentRejectedError(ProviderCallError):
    """Report a provider-side content inspection rejection for one record."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        operation: str,
        attempts: int,
        reason_code: str,
        http_status: int | None = None,
        request_id: str | None = None,
    ) -> None:
        """Retain the stable rejection code without storing response content."""

        super().__init__(
            message,
            provider=provider,
            operation=operation,
            attempts=attempts,
            http_status=http_status,
            request_id=request_id,
        )
        if not isinstance(reason_code, str) or not reason_code:
            raise ValueError("reason_code must not be empty")
        self.reason_code = reason_code

    def to_dict(self) -> dict[str, object]:
        """Return safe diagnostics including the stable provider reason code."""

        value = super().to_dict()
        value["reason_code"] = self.reason_code
        return value


def invalid_provider_response_schema(
    *,
    provider: str,
    operation: str,
    attempts: int,
) -> ProviderContentRejectedError:
    """Build the record-scoped failure used after schema retries are exhausted."""

    return ProviderContentRejectedError(
        "provider returned an invalid response schema after all validation retries",
        provider=provider,
        operation=operation,
        attempts=attempts,
        reason_code="invalid_response_schema",
    )
