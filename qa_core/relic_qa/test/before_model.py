import logging
from typing import Any

from langchain.agents.middleware import before_model
from langchain.agents import AgentState
from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime

from ..types import ResponseSchema

logger = logging.getLogger(__name__)


@before_model()
def check_messages(state: AgentState[ResponseSchema], runtime: Runtime) -> None:

    logger.debug(state["messages"])

    return None
