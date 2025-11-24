from argparse import ArgumentParser
import os
import logging
import logging.config
from httpx import HTTPStatusError
from pathlib import Path
from typing import Iterable

import yaml
from dotenv import load_dotenv

from .embedder import DataHouse
from .ingest import load_codes
from .vector_db import add_texts
from .vector_db.chroma import ChromaCollections
from .embedder import DataHouse

logger = logging.getLogger(__name__)

load_dotenv()


def build_index(
    chunks: Iterable[str],
    tenant_name: str,
    database_name: str,
    collection_name: str,
    force_reset: bool = False,
):

    CHROMA_DB_URL = os.getenv("CHROMA_DB_URL")
    if CHROMA_DB_URL is None:
        raise RuntimeError("env parameters need to be set")

    EMBEDDER_URL = os.getenv("EMBEDDER_URL")
    if EMBEDDER_URL is None:
        raise RuntimeError("env parameters need to be set")

    embedder = DataHouse(EMBEDDER_URL)

    logger.info("Building index...")
    collections = ChromaCollections(CHROMA_DB_URL, tenant_name, database_name)

    if force_reset:
        collections.delete_collection(collection_name)

    collection = collections.ensure(collection_name)

    add_texts(
        [chunk for chunk in chunks],
        embedder,
        collection,
    )

    logger.info(f"Index saved to db: {tenant_name}/{database_name}/{collection_name}")


if __name__ == "__main__":

    arg_parser = ArgumentParser()
    arg_parser.add_argument("code_position")
    args = arg_parser.parse_args()

    logging_config_path = Path(__file__).parent / "logging_configs.yaml"
    logging_config = yaml.safe_load(logging_config_path.read_text())
    logging.config.dictConfig(logging_config)

    logger.info(f"Loading code from: {args.code_position}")
    chunks = load_codes(args.code_position)

    try:
        build_index(chunks, "local", "codes", "relic", force_reset=True)
    except HTTPStatusError as e:

        res = e.response
        logger.error(f"{res.status_code}: {res.text}")
