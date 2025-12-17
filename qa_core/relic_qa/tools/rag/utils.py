import logging
from functools import wraps
from typing import (
    Any,
    Callable,
    Concatenate,
    Generator,
    Iterable,
    Mapping,
    NamedTuple,
    ParamSpec,
    Sequence,
    TypeVar,
)

from ...vector_db.chroma import ChromaCollection
from ...types import EmbedFn

type Id = str
type Text = str
type Metadata = Mapping[str, Any]

T = TypeVar("T")
P = ParamSpec("P")
R = TypeVar("R")

logger = logging.getLogger(__name__)


class Chunk(NamedTuple):
    id: Id
    text: Text | None
    metadata: Metadata | None


def batching(
    full: Iterable[T],
    batch_size: int = 20,
) -> Generator[Sequence[T], None, None]:
    itr = iter(full)
    batch: list[T] = []
    try:  # TODO: add thread pool
        while True:
            batch = []
            for _ in range(batch_size):
                batch.append(next(itr))
            yield batch

    except StopIteration:
        if batch:
            yield batch


def batch_first_arg(
    fn: Callable[Concatenate[Iterable[T], P], R], batch_size: int = 20
) -> Callable[Concatenate[Iterable[T], P], Generator[R, None, None]]:

    @wraps(fn)
    def batched_fn(
        first: Iterable[T], *args: P.args, **kwargs: P.kwargs
    ) -> Generator[R, None, None]:
        for batch in batching(first, batch_size=batch_size):
            yield fn(batch, *args, **kwargs)

    return batched_fn


@batch_first_arg
async def batched_add_texts(
    chunk: Iterable[Chunk],
    embed_fn: EmbedFn,
    collection: ChromaCollection,
    store_text: bool = True,
) -> None:
    ids: tuple[Id, ...]
    texts: tuple[Text, ...]
    metadatas: tuple[Metadata, ...]
    ids, texts, metadatas = zip(*chunk)

    embed_vectors = await embed_fn(texts)
    await collection.add(
        ids=ids,
        documents=texts if store_text else None,
        embeddings=embed_vectors,
        metadatas=metadatas,
    )
    count = await collection.count()
    logger.debug(f"batch added, data count: {count}")
