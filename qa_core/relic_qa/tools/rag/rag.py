from ...types import Embedder, Query
from ...vector_db.chroma import ChromaHttp, ChromaCollections
from .retriever import Retriever


class Rag:
    def __init__(
        self, chroma_url: str, embedder: Embedder, num_results: int = 10
    ) -> None:
        self.embedder_name = embedder.model_name
        self.retriever = Retriever(embedder, num_results)
        self.chroma = ChromaHttp(chroma_url)

    async def __call__(self, query: Query, tenant: str, database: str) -> list[str]:

        collection = await ChromaCollections(self.chroma, tenant, database).ensure(
            self.embedder_name
        )
        result = await self.retriever.retrieve(query, collection)

        return result
