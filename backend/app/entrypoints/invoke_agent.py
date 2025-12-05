import logging
from typing import Any

from langchain.agents.middleware.types import _InputAgentState
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from relic_qa.types import AgentContext

from .entrypoint_types import PayloadSource
from ..app_container import get_container

logger = logging.getLogger(__name__)


class LLMPayload(BaseModel):
    source: PayloadSource
    query: str

    def compose_context(self) -> AgentContext:
        db_args = self.source.get_db_args()

        return AgentContext(
            tenant=db_args.tenant,
            database=db_args.database,
        )


async def invoke_agent(payload: LLMPayload) -> dict[str, Any]:

    container = await get_container()

    agent_input = _InputAgentState(messages=[HumanMessage(payload.query)])

    result = await container.agent.ainvoke(
        agent_input, context=payload.compose_context()
    )
    logger.debug(result)
    return {"reply": str(result)}
