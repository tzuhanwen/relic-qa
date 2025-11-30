import logging
from functools import partial
from typing import Any

import chromadb
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableBranch,
    RunnableConfig,
    RunnableParallel,
    RunnablePassthrough,
    RunnableSerializable,
)
from langgraph.graph import StateGraph
from pydantic import BaseModel

from ..base_types import Embedder, Query
from ..configs import AgentConfig
from ..embedder import SelfImplemented
from ..llm import groq
from ..utils import RoutingCondition
from .rag_types import Decision, PolicyResult, ValidationResult
from .retriever import Retriever
from .strategy import KNNStrategy
from .policy import RagPolicy
from .validate import get_validate_chain

logger = logging.getLogger(__name__)


def get_decision(input: PolicyResult) -> Decision:
    return input["decision"]


def pick_query(d: PolicyResult) -> Query:
    return d["query"]


def no_rag(result: PolicyResult) -> None:
    return None


def pick_rag_result(result: dict[str, Any]) -> list[str] | None:
    """store validation result"""
    return result["rag"]


def get_validation_branch(
    validator: BaseChatModel,
    run_rag: Runnable[Query, list[str]],
    rag_policy: RagPolicy,
) -> RunnableSerializable[Query, list[str] | None]:

    ask_validator = get_validate_chain(validator)
    response_condition = RoutingCondition(get_decision)
    execute_decision = RunnableBranch[ValidationResult, list[str] | None](
        (response_condition.get(True), pick_query | run_rag),
        (response_condition.get(False), no_rag),
        no_rag,
    )
    store_validation = RunnableLambda(
        rag_policy.save_validation_sync, rag_policy.save_validation
    )

    runnable = (
        RunnableParallel[Query](
            {
                "query": RunnablePassthrough(),
                "decision": ask_validator,
            }
        )
        | RunnableParallel[ValidationResult](
            {"rag": execute_decision, "_store_result": store_validation}
        )
        | pick_rag_result
    )

    return runnable


initial_conditions = RoutingCondition(get_decision)


class RagState(BaseModel):
    query: str
    need_rag: bool | None = None
    rag_result: list[str] | None = None


class PolicyNode:

    def __init__(self, chroma_url: str, embedder: Embedder):

        self.strategy_factory = partial(KNNStrategy, confidence=0.75, num_neighbors=10)
        self.policy = RagPolicy(chroma_url, embedder, self.strategy_factory)

    def __call__(self, state: RagState, config: RunnableConfig) -> RagState:

        return RagState(query=state.query, need_rag=self.policy.need_rag(state.query))


def get_rag_chain(
    config: AgentConfig,
    num_results: int = 10,
) -> RunnableSerializable[Query, list[str] | None]:

    chroma_url = config.vector_db_url
    embedder = SelfImplemented(config.embedder)

    check_if_rag_is_needed = PolicyNode(chroma_url, embedder)

    collection = chromadb.HttpClient(
        chroma_url, database="knowledgebase"
    ).get_or_create_collection("codes")
    rag = Retriever(collection, embedder, num_results=num_results)

    # ask LLM to rag or not when not sure
    rag_validator = groq(config.rag_validator)
    validate_and_rag = get_validation_branch(rag_validator, rag, policy)

    return RunnableParallel[Query](
        {"query": RunnablePassthrough(), "decision": check_if_rag_is_needed}
    ) | RunnableBranch[PolicyResult, list[str] | None](
        (initial_conditions.get(True), pick_query | rag),
        (initial_conditions.get(False), no_rag),
        pick_query | validate_and_rag,
    )
