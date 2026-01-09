import json
import logging
from dataclasses import dataclass
from pathlib import Path

from langchain.agents.middleware.types import _InputAgentState
from langchain_core.messages import HumanMessage
from langsmith import traceable
from sqlalchemy.orm import Session

from relic_qa.agents import Agent, build_qa_agent
from relic_qa.configs import LLMConfig
from relic_qa.tools.rag import RagSystem
from relic_qa.vector_db.chroma import ChromaHttp
from relic_qa.types import Embedder

from app.services.resource import ChromaResolution


logger = logging.getLogger(__name__)


@dataclass
class AgentContext:
    tenant: str  # used for rag
    database: str  # used for rag


def compose_agent(llm: LLMConfig, rag: RagSystem) -> Agent[AgentContext]:

    agent = build_qa_agent(llm, tools=[rag.get_tool()], context_schema=AgentContext)
    return agent


class StepWriter:  # only for debug

    def __init__(self, dir: Path | str) -> None:

        temp_dir = Path(dir) / "temp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir = temp_dir
        self.i = 0

    def write(self, text: str) -> None:
        temp_file_path = self.temp_dir / f"chunk_{self.i}.py"
        temp_file_path.write_text(json.dumps(text))
        self.i += 1


@traceable
async def invoke_agent(
    query: str,
    chroma_resolution: ChromaResolution,
    agent: Agent[AgentContext],
) -> str:

    agent_input = _InputAgentState(messages=[HumanMessage(query)])

    agent_context = AgentContext(
        tenant=chroma_resolution.tenant,
        database=chroma_resolution.database,
    )
    # thread_id = f"{agent_context.tenant}/{agent_context.database}"

    # stream = agent.astream(
    #     agent_input,
    #     context=agent_context,
    #     # config={"configurable": {"thread_id": thread_id}},
    #     stream_mode="values",
    # )

    # from app.container import get_container
    # writer = StepWriter(get_container().config.save_dir)  # for debug only

    # chunk = None
    # async for chunk in stream:
    #     writer.write(str(chunk))

    # if chunk is not None:
    #     logger.debug(chunk)

    # return str(chunk)

    result = await agent.ainvoke(
        agent_input,
        context=agent_context,
        # config={"configurable": {"thread_id": thread_id}},
    )
    response = result["messages"][-1].content

    logger.debug(response)

    return response
