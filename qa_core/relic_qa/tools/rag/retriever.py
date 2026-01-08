import logging
from typing import Sequence

from ...types import Embedder, Query
from ...vector_db.chroma import (
    ChromaHttp,
    ChromaCollections,
    ChromaCollection,
    QueryResult,
)


class Retriever[MetadataT]:
    def __init__(
        self, chroma_url: str, embedder: Embedder, num_results: int = 10
    ) -> None:
        self.embedder_name = embedder.model_name
        self.embedder = embedder
        self.num_results = num_results
        self.chroma = ChromaHttp(chroma_url)

    async def __call__(
        self, queries: Sequence[Query], tenant: str, database: str
    ) -> QueryResult[MetadataT]:

        collection: ChromaCollection[MetadataT] = await ChromaCollections(
            self.chroma, tenant, database
        ).ensure(self.embedder_name)

        embeddings = await self.embedder(queries)
        result = await collection.query(embeddings, n_results=self.num_results)

        return result
