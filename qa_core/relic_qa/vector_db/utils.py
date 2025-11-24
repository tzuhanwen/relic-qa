import logging
from typing import cast, Iterable

from .chroma import ChromaCollection
from ..bases import EmbedFn

logger = logging.getLogger(__name__)


class Retriever:
    def __init__(
        self, collection: ChromaCollection, embed_fn: EmbedFn, num_results: int = 5
    ) -> None:
        self.collection = collection
        self.embed = embed_fn
        self.num_results = num_results

    def __call__(self, query: str):
        vec = self.embed([query])
        result = self.collection.query(vec, n_results=self.num_results)

        docs = [
            {"page_content": doc, "metadata": {"id": _id}}
            for doc, _id in zip(result["documents"][0], result["ids"][0])
        ]
        return docs


def add_texts(
    texts: Iterable[str],
    embed_fn: EmbedFn,
    collection: ChromaCollection,
    batch_size: int = 20,
):
    itr = iter(enumerate(texts))
    idx_text_pairs: list[tuple[int, str]] = []
    try:
        while True:
            idx_text_pairs = []
            for _ in range(batch_size):
                idx_text_pairs.append(next(itr))
            ids, batch = cast(tuple[list[int], list[str]], zip(*idx_text_pairs))
            _add_text_batch(batch, [f"id-{i}" for i in ids], embed_fn, collection)
    except StopIteration:
        if idx_text_pairs:
            ids, batch = cast(tuple[list[int], list[str]], zip(*idx_text_pairs))
            _add_text_batch(batch, [f"id-{i}" for i in ids], embed_fn, collection)


def _add_text_batch(
    texts: list[str],
    ids: list[str],
    embed_fn: EmbedFn,
    collection: ChromaCollection,
):
    embed_vectors = embed_fn(texts)
    result = collection.add(
        ids=ids,
        documents=texts,
        embeddings=embed_vectors,
    )
    logger.debug(collection.count())

    return result
