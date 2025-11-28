import os
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables.config import RunnableConfig
from langchain_core.runnables import Runnable
from langchain_core.messages import AIMessage
from pydantic import SecretStr

from langchain_groq import ChatGroq


def groq(model_name: str, temperature=0.1) -> BaseChatModel:

    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    if GROQ_API_KEY is None:
        raise RuntimeError("env parameters need to be set")

    return ChatGroq(
        model=model_name,
        api_key=SecretStr(GROQ_API_KEY),
        temperature=temperature,
    )


class Groq(Runnable[str, AIMessage]):

    def __init__(self, model_name: str, temperature=0.1) -> None:

        self.llm = groq(model_name, temperature)
        self.temperature = temperature

    def invoke(
        self, input: str, config: RunnableConfig | None = None, **kwargs: Any
    ) -> AIMessage:
        return self.llm.invoke(input)
