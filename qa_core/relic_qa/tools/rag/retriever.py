from typing import Sequence

from ...types import Embedder, Query
from ...vector_db.chroma import (
    ChromaCollections,
    ChromaCollection,
    QueryResult,
)


class Retriever[MetadataT]:
    def __init__(self, embedder: Embedder, num_results: int = 10) -> None:
        self.embedder_name = embedder.model_name
        self.embedder = embedder
        self.num_results = num_results

    async def retrieve(
        self, queries: Sequence[Query], collections: ChromaCollections
    ) -> QueryResult[MetadataT]:

        collection: ChromaCollection[MetadataT] = await collections.ensure(
            self.embedder_name
        )

        embeddings = await self.embedder(queries)
        result = await collection.query(embeddings, n_results=self.num_results)

        return result
