from abc import ABC, abstractmethod
from typing import Any, Protocol, Sequence


class EmbedFn(Protocol):

    def __call__(self, texts: list[str]) -> list[list[float]]: ...


class Embedder(ABC):

    @abstractmethod
    def __call__(self, texts: list[str]) -> list[list[float]]: ...
