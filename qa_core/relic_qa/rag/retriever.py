import logging
from typing import Any
from chromadb import Collection

from langchain_core.runnables import Runnable
from langchain_core.runnables.config import RunnableConfig

from ..base_types import EmbedFn, Query

logger = logging.getLogger(__name__)


class Retriever(Runnable[Query, list[str]]):
    def __init__(
        self, collection: Collection, embed_fn: EmbedFn, num_results: int = 10
    ) -> None:
        self.collection = collection
        self.embed = embed_fn
        self.num_results = num_results

    def invoke(
        self, input: Query, config: RunnableConfig | None = None, **kwargs: Any
    ) -> list[str]:
        logger.debug(f"Retriever, {input=}")
        return self.retrieve(input)

    def retrieve(self, query: Query) -> list[str]:
        embeddings = self.embed([query])
        result = self.collection.query(embeddings, n_results=self.num_results)
        docs = result["documents"]
        if docs is None:
            # error of chroma
            raise RuntimeError("documents not in chroma query results")

        return docs[0]
