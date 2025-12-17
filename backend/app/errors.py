class ServiceError(Exception):
    """Base class for service-layer errors."""


class InvalidPayload(ServiceError):
    pass


class UnsupportedSource(ServiceError):
    def __init__(self, source: str):
        self.source = source
