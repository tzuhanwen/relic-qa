import logging
import textwrap
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable, Iterable, NamedTuple, Protocol, Sequence

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

type Query = str
type RagFn = Callable[[Query, RunnableConfig], Awaitable[list[str]]]

logger = logging.getLogger(__name__)


class TextSpan(NamedTuple):
    start: int
    end: int


class TextSpanExtractor(Protocol):

    method_name: str
    config: dict[str, Any]

    def __call__(
        self, text: str, content_type: str | None = None
    ) -> Iterable[TextSpan]: ...


class EmbedFn(Protocol):
    # OneOrMany in chroma is of type `T | list[T]`, where T needs to be covariant,
    # so list[Sequence[...]] is necessary
    async def __call__(self, texts: Sequence[str]) -> list[Sequence[float]]: ...


class Embedder(ABC):

    @property
    @abstractmethod
    def model_name(self) -> str:
        """used to separate embedding collection in the vector db"""

    @abstractmethod
    async def __call__(self, texts: Sequence[str]) -> list[Sequence[float]]: ...

    def _log_texts(self, texts: Sequence[str]) -> None:
        first_text_short = textwrap.shorten(texts[0], width=80, placeholder="...")
        logger.debug(
            f"embedder called with texts: [{first_text_short}, ...({len(texts)})...]"
        )


class AgentContext(BaseModel):
    tenant: str
    database: str


class ResponseSchema(BaseModel):
    pass
