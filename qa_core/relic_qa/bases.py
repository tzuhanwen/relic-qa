import logging
import textwrap
from abc import ABC, abstractmethod
from typing import Any, Protocol, Sequence

logger = logging.getLogger(__name__)


class EmbedFn(Protocol):

    def __call__(self, texts: list[str]) -> list[list[float]]: ...


class Embedder(ABC):

    @abstractmethod
    def __call__(self, texts: list[str]) -> list[list[float]]:
        first_text_short = textwrap.shorten(texts[0], width=80, placeholder="...")
        logger.debug(f"[{first_text_short}, ...({len(texts)})...]")
