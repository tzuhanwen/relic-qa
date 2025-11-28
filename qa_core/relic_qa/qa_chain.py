import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableSerializable,
)

from .base_types import Query
from .embedder import SelfImplemented
from .llm import Groq, groq
from .rag import get_rag_chain
from .utils import logging_input

load_dotenv()


def concat_rag_result(results: list[str] | None) -> str:
    if results is None:
        return ""
    return "\n\n".join(results) + "\n\n"


def load_qa_chain() -> RunnableSerializable[Query, str]:

    EMBEDDER_URL = os.getenv("EMBEDDER_URL")
    if EMBEDDER_URL is None:
        raise RuntimeError("env parameters need to be set")

    EMBEDDER_MODEL = os.getenv("EMBEDDER_MODEL")
    if EMBEDDER_MODEL is None:
        raise RuntimeError("env parameters need to be set")

    CHROMA_DB_URL = os.getenv("CHROMA_DB_URL")
    if CHROMA_DB_URL is None:
        raise RuntimeError("env parameters need to be set")

    embedder = SelfImplemented(EMBEDDER_URL, EMBEDDER_MODEL)

    rag_validator = groq("llama-3.1-8b-instant", temperature=0.1)
    rag_chain = get_rag_chain(CHROMA_DB_URL, embedder, rag_validator, num_results=5)

    llm = Groq("meta-llama/llama-4-scout-17b-16e-instruct", temperature=0.1)

    # 3. Prompt（2.0 必寫）
    prompt = ChatPromptTemplate.from_template(
        "You are a helpful QA assistant. "
        "Use the following context to answer the user's question. "
        "Context: "
        "{context}"
        "Question: "
        "{question}"
    )

    # 4. LCEL pipeline（正式的 2.0 寫法）
    chain = (
        RunnableParallel[Query](
            {
                "context": rag_chain | concat_rag_result,
                "question": RunnablePassthrough(),
            }
        )
        | prompt
        | logging_input(llm, "prompt")
        | StrOutputParser()
    )

    return chain
