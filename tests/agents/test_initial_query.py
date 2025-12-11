import asyncio
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain.tools import ToolRuntime, tool
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import ParrotFakeChatModel
from pydantic import BaseModel, Field

from relic_qa.llm import groq
from backend.app.config import load_config

from ..utils import AsyncRunner

load_dotenv()

llm = ParrotFakeChatModel()
agent = create_agent(model=llm, system_prompt="this is the prompt")
runner = AsyncRunner(agent)

res = runner.ainvoke(
    {
        "messages": [
            {"role": "user", "content": "test"},
            {"role": "user", "content": "test2"},
        ]
    }
)

print(res)
