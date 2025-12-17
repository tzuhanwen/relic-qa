import logging
from typing import Sequence

from ...types import Embedder, EmbedFn, Query
from ...vector_db.chroma import (
    ChromaHttp,
    ChromaCollections,
    ChromaCollection,
    QueryResult,
)

logger = logging.getLogger(__name__)


class Retriever[MetadataT]:
    def __init__(self, embed_fn: EmbedFn, num_results: int = 10) -> None:
        self.embed = embed_fn
        self.num_results = num_results

    async def retrieve(
        self, queries: Sequence[Query], collection: ChromaCollection[MetadataT]
    ) -> QueryResult[MetadataT]:
        embeddings = await self.embed(queries)
        result = await collection.query(embeddings, n_results=self.num_results)

        return result


class Rag[MetadataT]:
    def __init__(
        self, chroma_url: str, embedder: Embedder, num_results: int = 10
    ) -> None:
        self.embedder_name = embedder.model_name
        self.retriever = Retriever[MetadataT](embedder, num_results)
        self.chroma = ChromaHttp(chroma_url)

    async def __call__(
        self, queries: Sequence[Query], tenant: str, database: str
    ) -> QueryResult[MetadataT]:

        collection: ChromaCollection[MetadataT] = await ChromaCollections(
            self.chroma, tenant, database
        ).ensure(self.embedder_name)
        result = await self.retriever.retrieve(queries, collection)
        logger.debug(f"{result=}")

        return result
