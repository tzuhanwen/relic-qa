from typing import Literal, Protocol, Self, Sequence, TypeAlias, TypedDict

from pydantic import BaseModel

from ..base_types import Query
from ..vector_db.chroma import QueryResult

type RagDecisionRaw = Literal["RAG", "NO_RAG", "UNKNOWN"]
type RagDecision = Literal["RAG", "NO_RAG"]


class StrategyData(BaseModel):
    embeddings: list[Sequence[float]]
    documents: list[str]
    decisions: list[bool]
    distances: list[float]

    @classmethod
    def from_query_result(cls, query_result: QueryResult) -> Self:
        if (
            query_result.embeddings is None
            or query_result.documents is None
            or query_result.metadatas is None
            or query_result.distances is None
        ):
            # error of chroma
            raise RuntimeError("metasdatas not in chroma query results")

        decisions = [metadata["decision"] for metadata in query_result.metadatas[0]]

        return cls(
            embeddings=query_result.embeddings[0],
            documents=query_result.documents[0],
            decisions=decisions,
            distances=query_result.distances[0],
        )


class QueryDBFn(Protocol):
    async def __call__(self, query: str, num_results: int = 10) -> StrategyData: ...


class Strategy(Protocol):
    async def __call__(self, query: Query) -> bool | None:
        """return None when not sure"""


class StrategyFactory(Protocol):
    def __call__(self, query_fn: QueryDBFn) -> Strategy: ...


class RagState(TypedDict, total=False):
    query: str
    need_rag: bool | None
    rag_result: list[str]


class ValidationState(TypedDict, total=False):
    query: Query
    decision_raw: RagDecisionRaw
    decision: RagDecision
