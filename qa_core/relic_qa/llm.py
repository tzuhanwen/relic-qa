import os
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables.config import RunnableConfig
from langchain_core.runnables import Runnable
from langchain_core.messages import AIMessage
from pydantic import SecretStr

from langchain_groq import ChatGroq

from .configs import LLMConfig


def groq(config: LLMConfig) -> BaseChatModel:

    api_key = config.api_key
    if api_key is None:
        raise ValueError("api_key is needed for Groq model")

    return ChatGroq(
        model=config.model_name,
        api_key=SecretStr(api_key),
        temperature=config.temperature,
        name="groq",
    )


class Groq(Runnable[str, AIMessage]):

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.llm = groq(config)

    def invoke(
        self, input: str, config: RunnableConfig | None = None, **kwargs: Any
    ) -> AIMessage:
        return self.llm.invoke(input, config, **kwargs)
