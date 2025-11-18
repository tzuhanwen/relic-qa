import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq

load_dotenv()


def load_qa_chain(persist_dir: str = "relic_index"):
    # 1. Embeddings + Vector Store
    embed = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )

    db = Chroma(
        persist_directory=persist_dir,
        embedding_function=embed,
    )

    retriever = db.as_retriever(search_kwargs={"k": 4})

    llm = ChatGroq(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        api_key=os.environ["GROQ_API_KEY"],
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
