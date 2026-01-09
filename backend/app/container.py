from dataclasses import dataclass
from typing import Self

import httpx
from sqlalchemy.orm import Session, sessionmaker

from relic_qa.agents import Agent
from relic_qa.embedder import SelfImplemented
from relic_qa.tools.rag import RagSystem

from app.db.base import setup_db
from app.services.agent import AgentContext, compose_agent

from .config import Config, load_config


@dataclass
class AppContainer:
    agent: Agent[AgentContext]
    config: Config
    session_maker: sessionmaker
    httpx: httpx.AsyncClient
    rag: RagSystem

    @classmethod
    def create(cls, config: Config) -> Self:
        session_maker = setup_db(config.db_url)
        embedder = SelfImplemented(config.embedder)
        httpx_client = httpx.AsyncClient()
        rag = RagSystem(
            config.vector_db_url, embedder, httpx_client, config.save_dir / "rag"
        )
        agent = compose_agent(config.llm, rag)

        return cls(
            agent=agent,
            config=config,
            session_maker=session_maker,
            httpx=httpx_client,
            rag=rag,
        )

    def make_session(self) -> Session:
        return self.session_maker()


_container: AppContainer | None = None


def setup_container() -> None:
    global _container
    _container = AppContainer.create(load_config())


def get_container() -> AppContainer:
    global _container
    assert _container is not None
    return _container
