import logging
from typing import Iterable, Sequence

import httpx

from .types import Embedder
from .configs import EmbedderConfig

logger = logging.getLogger(__name__)


class FakeEmbedder(Embedder):

    def __init__(self, config: EmbedderConfig) -> None:
        self.config = config

    @property
    def model_name(self) -> str:
        return "FakeEmbedder"

    async def __call__(self, texts: Iterable[str]) -> list[Sequence[float]]:
        await super().__call__(texts)

        embeddings = [[0.1, 0.2, 0.3, 0.4, 0.5] for text in texts]

        return embeddings


# https://github.com/data-house/embedding-service/pkgs/container/embedding-service
class DataHouse(Embedder):

    def __init__(self, config: EmbedderConfig) -> None:
        self.config = config

    @property
    def model_name(self) -> str:
        return "DataHouse"

    async def __call__(self, texts: Iterable[str]) -> list[Sequence[float]]:
        await super().__call__(texts)

        embeddings = [
            httpx.post(str(self.config.url / "embed"), json={"corpus": text}).json()[
                "embedding"
            ]
            for text in texts
        ]

        return embeddings


class SelfImplemented(Embedder):

    def __init__(self, config: EmbedderConfig) -> None:
        self.config = config
        if config.model_name is None:
            raise ValueError(f"model_name is needed for {self.__class__.__name__}")
        self._model_name = config.model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    async def __call__(self, texts: Iterable[str]) -> list[Sequence[float]]:
        await super().__call__(texts)

        response = httpx.post(
            str(self.config.url / "embed"), json={"texts": list(texts)}
        )
        if not response.is_success:
            logger.debug(f"{response.status_code=}, {response.text=}")

        embeddings = response.json()["embeddings"]

        return embeddings
