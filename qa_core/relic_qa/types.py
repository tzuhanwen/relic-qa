import logging
import textwrap
from abc import ABC, abstractmethod
from typing import Awaitable, Callable, Protocol, Sequence

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

type Query = str
type RagFn = Callable[[Query, RunnableConfig], Awaitable[list[str]]]

logger = logging.getLogger(__name__)


class EmbedFn(Protocol):
    # OneOrMany in chroma is of type `T | list[T]`, where T needs to be covariant,
    # so list[Sequence[...]] is necessary
    async def __call__(self, texts: list[str]) -> list[Sequence[float]]: ...


class Embedder(ABC):

    @property
    @abstractmethod
    def model_name(self) -> str:
        """used to separate embedding collection in the vector db"""

    @abstractmethod
    async def __call__(self, texts: list[str]) -> list[Sequence[float]]:
        first_text_short = textwrap.shorten(texts[0], width=80, placeholder="...")
        logger.debug(
            f"embedder called with texts: [{first_text_short}, ...({len(texts)})...]"
        )


class AgentContext(BaseModel):
    tenant: str
    database: str


class ResponseSchema(BaseModel):
    pass
