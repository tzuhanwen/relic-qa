import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

from .vector_db import ChromaHTTPClient, Retriever

load_dotenv()


def load_qa_chain(db_collection: str):

    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    if GROQ_API_KEY is None:
        raise RuntimeError("env parameters need to be set")

    CHROMA_DB_URL = os.getenv("CHROMA_DB_URL")
    if CHROMA_DB_URL is None:
        raise RuntimeError("env parameters need to be set")

    # 1. Embeddings + Vector Store
    embed = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )

    vector_db_client = ChromaHTTPClient(CHROMA_DB_URL, db_collection)
    retriever = Retriever(
        vector_db_client,
        embed,
    )

    llm = ChatGroq(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        api_key=GROQ_API_KEY,
        temperature=0.1,
    )

    # 3. Prompt（2.0 必寫）
    prompt = ChatPromptTemplate.from_template(
        "You are a helpful QA assistant."
        "Use the following context to answer the user's question."
        "Context:"
        "{context}"
        "Question:"
        "{question}"
    )

    # 4. LCEL pipeline（正式的 2.0 寫法）
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain
