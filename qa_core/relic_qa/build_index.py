import os
import logging
from dotenv import load_dotenv

from langchain_core.documents import Document

from .embedder import DataHouse
from .ingest import load_codes
from .vector_db import ChromaHTTPClient, add_texts

logger = logging.getLogger(__name__)

load_dotenv()


def build_index(chunks: list[Document], db_collection: str):

    CHROMA_DB_URL = os.getenv("CHROMA_DB_URL")
    if CHROMA_DB_URL is None:
        raise RuntimeError("env parameters need to be set")

    EMBEDDER_URL = os.getenv("EMBEDDER_URL")
    if EMBEDDER_URL is None:
        raise RuntimeError("env parameters need to be set")

    embedder = DataHouse(EMBEDDER_URL)

    logger.info("Building index...")
    vector_db_client = ChromaHTTPClient(CHROMA_DB_URL, db_collection)
    add_texts(
        [chunk.page_content for chunk in chunks],
        embedder,
        vector_db_client,
    )

    logger.info(f"Index saved to: {db_collection}")


if __name__ == "__main__":

    relic_path = "../relic/relic"
    print(f"Loading code from: {relic_path}")
    chunks = load_codes(relic_path)

    build_index(chunks, "relic_code")
