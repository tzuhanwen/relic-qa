import logging

import httpx

from .bases import Embedder

logger = logging.getLogger(__name__)


class FakeEmbedder(Embedder):

    def __init__(self, url: str):
        self.url = url

    def __call__(self, texts: list[str]) -> list[list[float]]:
        super().__call__(texts)

        embeddings = [[0.1, 0.2, 0.3, 0.4, 0.5] for text in texts]

        return embeddings


# https://github.com/data-house/embedding-service/pkgs/container/embedding-service
class DataHouse(Embedder):

    def __init__(self, url: str):
        self.url = url

    def __call__(self, texts: list[str]) -> list[list[float]]:
        super().__call__(texts)

        embeddings = [
            httpx.post(f"{self.url}/embed", json={"corpus": text}).json()["embedding"]
            for text in texts
        ]

        return embeddings


class IntentDescriptor(Embedder):

    def __init__(self, url: str):
        self.url = url

    def __call__(self, texts: list[str]) -> list[list[float]]:
        super().__call__(texts)

        embeddings = httpx.post(f"{self.url}/embed", json={"texts": texts}).json()[
            "embeddings"
        ]

        return embeddings
