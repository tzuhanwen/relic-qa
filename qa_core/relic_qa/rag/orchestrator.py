import logging
from functools import partial
from typing import Literal, Self, TypedDict

from langchain_core.runnables import RunnableConfig, RunnableSerializable
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command
from relic_qa.vector_db.chroma import ChromaHttp, ChromaCollections

from ..base_types import Embedder, Query
from ..configs import AgentConfig
from ..embedder import SelfImplemented
from ..llm import groq
from .policy import RagPolicy
from .rag_types import RagDecision
from .retriever import Retriever
from .strategy import KNNStrategy
from .validate import get_validation_edge

logger = logging.getLogger(__name__)


class RagState(TypedDict, total=False):
    query: str
    result: list[str] | None


def _gen_state(query: Query) -> RagState:
    return RagState(query=query)


class _RouteNode:
    def __init__(self, policy: RagPolicy) -> None:
        self.policy = policy

    @classmethod
    async def create(cls, chroma_url: str, embedder: Embedder) -> Self:
        strategy_factory = partial(KNNStrategy, confidence=0.75, num_neighbors=10)
        return cls(await RagPolicy.create(chroma_url, embedder, strategy_factory))

    async def __call__(
        self, state: RagState, config: RunnableConfig
    ) -> Command[RagDecision | Literal["validate"]]:
        result = await self.policy.need_rag(state["query"])
        match result:
            case True:
                decision = "RAG"
            case False:
                decision = "NO_RAG"
            case None:
                decision = "validate"

        return Command(goto=decision)


class _RetrieveNode:
    def __init__(
        self, chroma_url: str, embedder: Embedder, num_results: int = 10
    ) -> None:
        self.embedder_name = embedder.model_name
        self.retriever = Retriever(embedder, num_results)
        self.chroma = ChromaHttp(chroma_url)

    async def __call__(self, state: RagState, config: RunnableConfig) -> RagState:
        tenant = config["configurable"]["tenant"]
        database = config["configurable"]["database"]
        collection = await ChromaCollections(self.chroma, tenant, database).ensure(
            self.embedder_name
        )
        result = await self.retriever.retrieve(state["query"], collection)

        return RagState(result=result)


def _no_rag(state: RagState) -> RagState:
    return RagState(result=None)


def _pick_rag_result(state: RagState) -> list[str] | None:
    """store validation result"""
    return state["result"]


async def get_rag_chain(
    config: AgentConfig,
    num_results: int = 10,
) -> RunnableSerializable[Query, list[str] | None]:
    chroma_url = config.vector_db_url
    embedder = SelfImplemented(config.embedder)

    router = await _RouteNode.create(chroma_url, embedder)
    rag = _RetrieveNode(chroma_url, embedder, num_results=num_results)

    # ask LLM to rag or not when not sure
    rag_validator = groq(config.rag_validator)
    validate_and_route = get_validation_edge(rag_validator, router.policy)

    graph = StateGraph(state_schema=RagState)
    graph.add_node("check_if_rag_is_needed", router)
    graph.add_node("validate", validate_and_route)
    graph.add_edge(START, "check_if_rag_is_needed")

    graph.add_node("RAG", rag)
    graph.add_node("NO_RAG", _no_rag)

    graph.add_edge(["RAG", "NO_RAG"], END)

    runnable = _gen_state | graph.compile() | _pick_rag_result
    return runnable
