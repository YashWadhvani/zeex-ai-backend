"""Custom domain exceptions for structured, safe API error responses."""

from typing import Any, Optional


class ZeexBaseError(Exception):
    """Base application exception that maps cleanly to an HTTP error response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        error_code: str = "INTERNAL_ERROR",
        details: Optional[Any] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details


class AudioValidationError(ZeexBaseError):
    """Raised when an uploaded audio file is missing, empty, oversized, or corrupted."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        error_code: str = "INVALID_AUDIO_FILE",
        details: Optional[Any] = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            error_code=error_code,
            details=details,
        )


class ConfigurationError(ZeexBaseError):
    """Raised when required server configuration (e.g., GEMINI_API_KEY) is missing."""

    def __init__(
        self,
        message: str = "Gemini API is not configured on the server.",
        *,
        error_code: str = "GEMINI_NOT_CONFIGURED",
    ) -> None:
        super().__init__(message, status_code=503, error_code=error_code)


class AIServiceError(ZeexBaseError):
    """Raised when Gemini API processing or structured response validation fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        error_code: str = "AI_PROCESSING_ERROR",
        details: Optional[Any] = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            error_code=error_code,
            details=details,
        )


class ResourceNotFoundError(ZeexBaseError):
    """Raised when a requested visit or record does not exist."""

    def __init__(self, message: str = "Requested resource was not found.") -> None:
        super().__init__(message, status_code=404, error_code="NOT_FOUND")
