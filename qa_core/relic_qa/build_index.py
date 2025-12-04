import asyncio
import os
import logging
import logging.config
from argparse import ArgumentParser
from httpx import HTTPStatusError
from pathlib import Path
from typing import cast, Iterable

import yaml
from dotenv import load_dotenv
from langchain_core.documents import Document

from .base_types import Embedder
from .ingest import load_codes
from .rag.utils import add_texts
from .vector_db.chroma import ChromaCollections
from .embedder import SelfImplemented

logger = logging.getLogger(__name__)


async def build_index(
    chunks: Iterable[Document],
    collection_name: str,
    collections: ChromaCollections,
    embedder: Embedder,
    force_reset: bool = False,
) -> None:

    logger.info("Building index...")

    if force_reset:
        await collections.delete_collection(collection_name)

    collection = await collections.ensure(collection_name)

    await add_texts(chunks, embedder, collection)

    logger.info(
        f"Index saved to db: {collections.tenant_name}"
        f"/{collections.db_name}/{collection_name}"
    )


if __name__ == "__main__":

    arg_parser = ArgumentParser()
    arg_parser.add_argument("code_position")
    args = arg_parser.parse_args()

    logging_config_path = Path(__file__).parent / "logging_configs.yaml"
    logging_config = yaml.safe_load(logging_config_path.read_text())
    logging.config.dictConfig(logging_config)

    load_dotenv()

    CHROMA_DB_URL = os.getenv("CHROMA_DB_URL")
    if CHROMA_DB_URL is None:
        raise RuntimeError("env parameters need to be set")

    EMBEDDER_URL = os.getenv("EMBEDDER_URL")
    if EMBEDDER_URL is None:
        raise RuntimeError("env parameters need to be set")

    EMBEDDER_MODEL = os.getenv("EMBEDDER_MODEL")
    if EMBEDDER_MODEL is None:
        raise RuntimeError("env parameters need to be set")

    embedder = SelfImplemented(EMBEDDER_URL, EMBEDDER_MODEL)
    collections = ChromaCollections(CHROMA_DB_URL, database="knowledgebase")

    logger.info(f"Loading code from: {args.code_position}")
    chunks = load_codes(args.code_position)

    try:
        build_task = build_index(
            chunks, "codes", collections, embedder, force_reset=True
        )
        asyncio.run(build_task)

    except HTTPStatusError as e:
        res = e.response
        logger.error(f"{res.status_code}: {res.text}")
