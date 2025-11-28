import logging
from functools import partial
from typing import Any

import chromadb
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableBranch,
    RunnableParallel,
    RunnablePassthrough,
    RunnableSerializable,
)

from ..base_types import Embedder, Query
from .rag_types import Decision
from ..utils import RoutingCondition
from .rag_types import PolicyResult, ValidationResult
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
    store_validation = RunnableLambda(rag_policy.save_validation)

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


def get_rag_chain(
    chroma_url: str, embedder: Embedder, validator: BaseChatModel, num_results: int = 10
) -> RunnableSerializable[Query, list[str] | None]:

    collection = chromadb.HttpClient(
        chroma_url, database="knowledgebase"
    ).get_or_create_collection("codes")

    rag = Retriever(collection, embedder, num_results=num_results)

    strategy_factory = partial(KNNStrategy, confidence=0.75, num_neighbors=10)
    policy = RagPolicy(chroma_url, embedder, strategy_factory)
    check_if_rag_is_needed = RunnableLambda(policy.need_rag)

    # ask LLM to rag or not when not sure
    validate_and_rag = get_validation_branch(validator, rag, policy)

    return RunnableParallel[Query](
        {"query": RunnablePassthrough(), "decision": check_if_rag_is_needed}
    ) | RunnableBranch[PolicyResult, list[str] | None](
        (initial_conditions.get(True), pick_query | rag),
        (initial_conditions.get(False), no_rag),
        pick_query | validate_and_rag,
    )
