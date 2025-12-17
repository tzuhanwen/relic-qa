import logging
from pathlib import Path
from typing import Iterable, NamedTuple, Sequence

from sqlalchemy.orm import Session

from relic_qa.configs import EmbedderConfig
from relic_qa.embedder import SelfImplemented
from relic_qa.tools.rag.utils import Chunk, batched_add_texts
from relic_qa.types import TextSpanExtractor
from relic_qa.vector_db.chroma import ChromaCollections

from app.api.payloads import FilePayload
from app.db.repos import FileRepo
from app.db.entities import Datastore, File, Partition, TextSpan, EmbeddingSet
from app.domain.embedding import EmbeddingMetadata
from app.domain.spec import FileSpec

logger = logging.getLogger(__name__)


class ExtractionResult(NamedTuple):
    file: File
    partition: Partition


class IndexBuilder:

    def __init__(
        self,
        text_span_extractor: TextSpanExtractor,
        embedder_config: EmbedderConfig,
    ) -> None:
        self.text_span_extractor = text_span_extractor
        self.embedder = SelfImplemented(embedder_config)

    async def build_index(
        self,
        payloads: Iterable[FilePayload],
        file_dir: Path,
        message_id: str | None,
        sender_id: str,
        db: Session,
        datastore: Datastore,
        collections: ChromaCollections,
    ):
        logger.debug("start building index")

        inserted_file_ids = self._archive_files(
            payloads, file_dir, message_id, sender_id, db, datastore
        )
        extraction_result = self._split_files_and_save_spans(inserted_file_ids, db)
        await self._build_embeddings(extraction_result, db, collections)

    def _archive_files(
        self,
        payloads: Iterable[FilePayload],
        file_dir: Path,
        message_id: str | None,
        sender_id: str,
        db: Session,
        datastore: Datastore,
    ) -> Sequence[int]:
        with db.begin():

            specs = [
                FileSpec(file.filename, (file_dir / file.filename).read_text())
                for file in payloads
            ]

            inserted_file_ids = FileRepo(db).insert_files_ignore_duplicates(
                specs,
                datastore,
                message_id,
                sender_id,
            )
            logger.debug(f"{inserted_file_ids=}")
            return inserted_file_ids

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
