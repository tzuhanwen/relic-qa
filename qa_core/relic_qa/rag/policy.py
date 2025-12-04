import hashlib
from typing import Self

from ..base_types import Embedder, Query
from ..vector_db.chroma import ChromaHttp, ChromaCollection, ChromaCollections
from .rag_types import StrategyData, StrategyFactory, ValidationState


class RagPolicy:
    def __init__(
        self,
        rag_collection: ChromaCollection,
        embedder: Embedder,
        strategy_factory: StrategyFactory,
    ) -> None:
        self.rag_collection = rag_collection
        self.embedder = embedder
        self.strategy = strategy_factory(self._query)

    @classmethod
    async def create(
        cls,
        chroma_url: str,
        embedder: Embedder,
        strategy_factory: StrategyFactory,
    ) -> Self:

        return cls(
            await ChromaCollections(
                ChromaHttp(chroma_url), database="routing-rag"
            ).ensure(embedder.model_name),
            embedder,
            strategy_factory,
        )

    async def need_rag(self, query: Query) -> bool | None:
        """return None when not sure"""
        return await self.strategy(query)

    async def _query(self, query: str, num_results: int = 10) -> StrategyData:
        embedding = await self.embedder([query])
        res = await self.rag_collection.query(
            query_embeddings=embedding,
            n_results=num_results,
            include=["metadatas", "documents", "distances", "embeddings"],
        )

        return StrategyData.from_query_result(res)

    async def save_validation(self, state: ValidationState) -> None:
        query, decision_raw = state["query"], state["decision_raw"]
        if decision_raw == "UNKNOWN":
            return

        decision = True if decision_raw == "RAG" else False

        id_ = hashlib.sha256(query.encode())
        embeddings = await self.embedder([query])
        await self.rag_collection.add(
            [id_.hexdigest()], [query], embeddings, [{"decision": decision}]
        )
