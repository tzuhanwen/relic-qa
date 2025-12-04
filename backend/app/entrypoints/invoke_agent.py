from typing import Any, TypedDict

from pydantic import BaseModel

from .entrypoint_types import PayloadSource
from ..app_container import get_container


class Configurable(TypedDict):
    tenant: str
    database: str


class LLMPayload(BaseModel):
    source: PayloadSource
    query: str

    def compose_configurable(self) -> Configurable:
        return self.source.get_db_args()


async def invoke_agent(payload: LLMPayload) -> dict[str, Any]:

    container = await get_container()

    config = {
        "configurable": payload.compose_configurable(),
    }

    answer = await container.agent.ainvoke(payload.query, config=config)
    return {"reply": answer}
