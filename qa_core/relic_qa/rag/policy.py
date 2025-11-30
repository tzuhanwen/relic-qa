import hashlib

from ..base_types import Embedder, Query
from .rag_types import StrategyData, StrategyFactory, ValidationResult
from ..vector_db.chroma import ChromaHttp, ChromaCollections


class RagPolicy:

    def __init__(
        self,
        chroma_url: str,
        embedder: Embedder,
        strategy_factory: StrategyFactory,
    ) -> None:

        self.rag_collection = ChromaCollections(
            ChromaHttp(chroma_url), database="routing-rag"
        ).ensure_sync(embedder.model_name)

        self.embedder = embedder

        self.strategy = strategy_factory(self._query)

    def need_rag(self, query: Query) -> bool | None:
        """return None when not sure"""
        return self.strategy(query)

    async def _query(self, query: str, num_results: int = 10) -> StrategyData:

        embedding = self.embedder([query])
        res = await self.rag_collection.query(
            query_embeddings=embedding,
            n_results=num_results,
            include=["metadatas", "documents", "distances", "embeddings"],
        )

        return StrategyData.from_query_result(res)

    async def save_validation(self, result: ValidationResult) -> None:
        query, decision = result["query"], result["decision"]
        if decision is None:
            return

        id_ = hashlib.sha256(query.encode())
        embeddings = self.embedder([query])
        await self.rag_collection.add(
            [id_.hexdigest()], [query], embeddings, [{"decision": decision}]
        )

    def save_validation_sync(self, result: ValidationResult) -> None:
        query, decision = result["query"], result["decision"]
        if decision is None:
            return

        id_ = hashlib.sha256(query.encode())
        embeddings = self.embedder([query])
        self.rag_collection.add_sync(
            [id_.hexdigest()], [query], embeddings, [{"decision": decision}]
        )
