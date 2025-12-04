import hashlib
import logging
from typing import Any, cast, Iterable

from langchain_core.documents import Document

from ..vector_db.chroma import ChromaCollection
from ..base_types import EmbedFn

logger = logging.getLogger(__name__)


async def add_texts(
    docs: Iterable[Document],
    embed_fn: EmbedFn,
    collection: ChromaCollection,
    batch_size: int = 20,
):
    itr = iter(enumerate(docs))
    idx_text_pairs: list[tuple[int, Document]] = []
    try:  # TODO: add thread pool
        while True:
            idx_text_pairs = []
            for _ in range(batch_size):
                idx_text_pairs.append(next(itr))
            ids, batch = cast(tuple[list[int], list[Document]], zip(*idx_text_pairs))
            await _add_document_batch(
                batch, [f"id-{i}" for i in ids], embed_fn, collection
            )
    except StopIteration:
        if idx_text_pairs:
            ids, batch = cast(tuple[list[int], list[Document]], zip(*idx_text_pairs))
            await _add_document_batch(
                batch, [f"id-{i}" for i in ids], embed_fn, collection
            )


async def _add_document_batch(
    docs: list[Document],
    ids: list[str],
    embed_fn: EmbedFn,
    collection: ChromaCollection,
):
    texts = [doc.page_content for doc in docs]
    embed_vectors = await embed_fn(texts)
    result = await collection.add(
        ids=ids,
        documents=texts,
        embeddings=embed_vectors,
        metadatas=[doc.metadata for doc in docs],
    )
    count = await collection.count()
    logger.debug(f"batch added, data count: {count}")

    return result
