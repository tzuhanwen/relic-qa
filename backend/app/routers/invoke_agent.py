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


import json
from pathlib import Path


class StepWriter:

    def __init__(self, dir: Path | str) -> None:

        temp_dir = Path(dir) / "temp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir = temp_dir
        self.i = 0

    def write(self, text: str) -> None:
        temp_file_path = self.temp_dir / f"chunk_{self.i}.py"
        temp_file_path.write_text(json.dumps(text))
        self.i += 1


async def invoke_agent(payload: LLMPayload) -> dict[str, Any]:

    container = await get_container()

    agent_input = _InputAgentState(messages=[HumanMessage(payload.query)])

    writer = StepWriter(container.config.save_dir)

    context = payload.compose_context()
    thread_id = f"{context.tenant}/{context.database}"

    stream = container.agent.astream(
        agent_input,
        context=payload.compose_context(),
        # config={"configurable": {"thread_id": thread_id}},
        stream_mode="values",
    )

    chunk = None
    async for chunk in stream:
        writer.write(str(chunk))

    if chunk is not None:
        logger.debug(chunk)

    return {"reply": str(chunk)}
