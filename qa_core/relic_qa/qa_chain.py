from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableSerializable,
)

from .base_types import Query
from .configs import AgentConfig
from .llm import Groq
from .rag import get_rag_chain
from .utils import RunnableLogger


def concat_rag_result(results: list[str] | None) -> str:
    if results is None:
        return ""
    return "\n\n".join(results) + "\n\n"


async def load_qa_agent(
    config: AgentConfig,
) -> RunnableSerializable[Query, str]:

    runnable_logger = RunnableLogger(config.log_dir)

    rag_chain = await get_rag_chain(config, num_results=5)

    llm = Groq(config.llm)
    llm_with_log = runnable_logger.logging_input(llm, "prompt")

    prompt = ChatPromptTemplate.from_template(
        "You are a helpful QA assistant. "
        "Use the following context to answer the user's question in 50 words. "
        "Context: "
        "{context}"
        "Question: "
        "{question}"
    )

    chain = (
        RunnableParallel[Query](
            {
                "context": rag_chain | concat_rag_result,
                "question": RunnablePassthrough(),
            }
        )
        | prompt
        | llm_with_log
        | StrOutputParser()
    )

    return chain
