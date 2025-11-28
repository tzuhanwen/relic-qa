import logging
from typing import Sequence

import httpx
from yarl import URL

from .base_types import Embedder

logger = logging.getLogger(__name__)


class FakeEmbedder(Embedder):

    def __init__(self, url: str):
        self.url = URL(url)

    @property
    def model_name(self) -> str:
        return "FakeEmbedder"

    def __call__(self, texts: list[str]) -> list[Sequence[float]]:
        super().__call__(texts)

        embeddings = [[0.1, 0.2, 0.3, 0.4, 0.5] for text in texts]

        return embeddings


# https://github.com/data-house/embedding-service/pkgs/container/embedding-service
class DataHouse(Embedder):

    def __init__(self, url: str):
        self.url = URL(url)

    @property
    def model_name(self) -> str:
        return "DataHouse"

    def __call__(self, texts: list[str]) -> list[Sequence[float]]:
        super().__call__(texts)

        embeddings = [
            httpx.post(str(self.url / "embed"), json={"corpus": text}).json()[
                "embedding"
            ]
            for text in texts
        ]

        return embeddings


class SelfImplemented(Embedder):

    def __init__(self, url: str, model_name: str) -> None:
        self.url = URL(url)
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def __call__(self, texts: list[str]) -> list[Sequence[float]]:
        super().__call__(texts)

        response = httpx.post(str(self.url / "embed"), json={"texts": texts})
        if not response.is_success:
            logger.debug(f"{response.status_code=}, {response.text=}")

        embeddings = response.json()["embeddings"]

        return embeddings
