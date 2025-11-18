import os
import logging
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from .ingest import load_codes
from .vector_db import ChromaHTTPClient, add_texts

logger = logging.getLogger(__name__)

load_dotenv()


def build_index(chunks: list[Document], db_collection: str):

    CHROMA_DB_URL = os.getenv("CHROMA_DB_URL")
    if CHROMA_DB_URL is None:
        raise RuntimeError("env parameters need to be set")

    logger.info(f"Total chunks: {len(chunks)}")

    embed = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )

    logger.info("Building index...")
    vector_db_client = ChromaHTTPClient(CHROMA_DB_URL, db_collection)
    add_texts(
        vector_db_client,
        embed.embed_documents,
        [chunk.page_content for chunk in chunks],
    )

    logger.info(f"Index saved to: {db_collection}")


if __name__ == "__main__":

    relic_path = "../relic/relic"
    print(f"Loading code from: {relic_path}")
    chunks = load_codes(relic_path)

    build_index(chunks, "relic_code")
