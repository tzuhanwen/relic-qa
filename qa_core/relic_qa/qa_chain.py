import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_groq import ChatGroq

from .vector_db.chroma import ChromaCollections
from .vector_db.utils import Retriever
from .embedder import DataHouse, IntentDescriptor

load_dotenv()


def load_qa_chain(db_collection: str):

    INTENT_EMBEDDER_URL = os.getenv("INTENT_EMBEDDER_URL")
    if INTENT_EMBEDDER_URL is None:
        raise RuntimeError("env parameters need to be set")

    EMBEDDER_URL = os.getenv("EMBEDDER_URL")
    if EMBEDDER_URL is None:
        raise RuntimeError("env parameters need to be set")

    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    if GROQ_API_KEY is None:
        raise RuntimeError("env parameters need to be set")

    CHROMA_DB_URL = os.getenv("CHROMA_DB_URL")
    if CHROMA_DB_URL is None:
        raise RuntimeError("env parameters need to be set")

    intent_descriptor = IntentDescriptor(INTENT_EMBEDDER_URL)

    embedder = DataHouse(EMBEDDER_URL)
    vector_collection = ChromaCollections(CHROMA_DB_URL, "local", "codes").ensure(
        db_collection
    )
    retriever = Retriever(vector_collection, embedder)

    llm = ChatGroq(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        api_key=GROQ_API_KEY,
        temperature=0.1,
    )

    # 3. Prompt（2.0 必寫）
    prompt = ChatPromptTemplate.from_template(
        "You are a helpful QA assistant. "
        "Use the following context to answer the user's question. "
        "Context: "
        "{context}"
        "Question: "
        "{question}"
    )

    # # 4. LCEL pipeline（正式的 2.0 寫法）
    # chain = (
    #     {"context": RunnableLambda(retriever), "question": RunnablePassthrough()}
    #     | prompt
    #     | llm
    #     | StrOutputParser()
    # )

    chain = RunnableLambda(intent_descriptor) | StrOutputParser()

    return chain
