class DomainError(Exception):
    status_code = 400


class NotFound(DomainError):
    status_code = 404


class TooLarge(DomainError):
    status_code = 413


class UnsupportedType(DomainError):
    status_code = 415


class InvalidDocument(DomainError):
    """Permanent processing failure: retrying cannot help."""
    status_code = 422


class Busy(DomainError):
    """Another worker holds the document, or one crashed while holding it."""
    status_code = 409


class Unavailable(DomainError):
    status_code = 503
