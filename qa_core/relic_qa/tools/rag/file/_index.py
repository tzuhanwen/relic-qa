import hashlib
import logging
from pathlib import Path
from typing import Iterable, NamedTuple, Sequence, TypedDict

from sqlalchemy.orm import Session

from relic_qa.tools.rag.utils import Chunk, batched_add_texts
from relic_qa.types import TextSpanExtractor, Embedder
from relic_qa.vector_db.chroma import ChromaCollections

from ..db.repos import FileRepo, FileSpec, StoredFile
from ..db.entities import File, Partition, TextSpan, EmbeddingSet

logger = logging.getLogger(__name__)


class ExtractionResult(NamedTuple):
    file: File
    partition: Partition


class EmbeddingMetadata(TypedDict):
    partition_id: int
    text_span_idx: int


class FileIndexer:

    def __init__(
        self,
        text_span_extractor: TextSpanExtractor,
        embedder: Embedder,
    ) -> None:
        self.text_span_extractor = text_span_extractor
        self.embedder = embedder

    async def build_index(
        self,
        filenames: Iterable[str],
        file_dir: Path,
        db: Session,
        collections: ChromaCollections,
    ) -> Sequence[StoredFile]:
        logger.debug("start building index")

        stored_files = self._archive_files(filenames, file_dir, db)
        # stored_files = list(stored_files)

        extraction_result = self._split_files_and_save_spans(
            [file.id for file in stored_files], db
        )
        await self._build_embeddings(extraction_result, db, collections)

        return stored_files

    def _archive_files(
        self,
        filenames: Iterable[str],
        file_dir: Path,
        db: Session,
    ) -> Sequence[StoredFile]:
        with db.begin():

            specs = [
                FileSpec(
                    filename,
                    content := (file_dir / filename).read_text(),
                    hashlib.sha256(content.encode()).hexdigest(),
                )
                for filename in filenames
            ]

            inserted_file_ids = FileRepo(db).insert_files_ignore_duplicates(
                specs,
            )
            logger.debug(f"{inserted_file_ids=}")
            return list(inserted_file_ids)

    def _split_files_and_save_spans(
        self, ids: Iterable[int], db: Session
    ) -> Sequence[ExtractionResult]:

        with db.begin():
            files = FileRepo(db).get_by_ids(ids)
            logger.debug(f"{files=}")

            results = []
            for file in files:
                partition = Partition(
                    method=self.text_span_extractor.method_name,
                    file_id=file.id,
                    config=self.text_span_extractor.config,
                )
                results.append(ExtractionResult(file, partition))
                for idx, span in enumerate(self.text_span_extractor(file.content)):
                    span_entity = TextSpan(
                        idx=idx,
                        start=span.start,
                        end=span.end,
                    )
                    logger.debug(f"{span_entity=}")
                    partition.spans.append(span_entity)

                db.add(partition)

        return results

    async def _build_embeddings(
        self,
        extraction: Sequence[ExtractionResult],
        db: Session,
        collections: ChromaCollections,
    ):
        with db.begin():
            chunks: list[Chunk] = []
            for file, partition in extraction:
                for i, span in enumerate(partition.spans):
                    text = file.content[span.start : span.end]
                    metadata = EmbeddingMetadata(
                        partition_id=partition.id, text_span_idx=span.idx
                    )
                    chunks.append(Chunk(str(i), text, metadata))

                embedding_set = EmbeddingSet(
                    partition_id=partition.id,
                    model=self.embedder.model_name,
                    vector_store="chroma",
                )
                partition.embedding_sets.append(
                    embedding_set
                )  # TODO: reorganize adding part to db repo

            collection = await collections.ensure(self.embedder.model_name)
            for task in batched_add_texts(
                chunks, self.embedder, collection, store_text=False
            ):
                await task
