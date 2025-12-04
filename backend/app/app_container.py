import asyncio
from dataclasses import dataclass
from typing import Self

from langchain_core.runnables import Runnable

from relic_qa.qa_chain import load_qa_agent
from relic_qa.base_types import Query

from .config import Config, load_config


@dataclass
class AppContainer:
    agent: Runnable[Query, str]

    @classmethod
    async def create(cls, config: Config) -> Self:
        agent = load_qa_agent(config.to_agent_config())

        return cls(agent=await agent)


_container: AppContainer | None = None
_lock = asyncio.Lock()


async def get_container() -> AppContainer:
    global _container
    async with _lock:
        if _container is None:
            _container = await AppContainer.create(load_config())
        return _container
