from dataclasses import dataclass
from typing import Generator, Iterable, Sequence

from sqlalchemy import (
    column,
    insert,
    select,
    tuple_,
    values,
)
from sqlalchemy.orm import Session

from .entities import File, Partition, TextSpan
from .entities.artifacts import EmbeddingSet, File


@dataclass
class FileSpec:
    filename: str
    content: str
    hash: str


@dataclass
class StoredFile:
    id: int
    filename: str
    hash: str


class FileRepo:

    def __init__(self, session: Session):
        self.session = session

    def insert_files_ignore_duplicates(
        self,
        files: Sequence[FileSpec],
    ) -> Iterable[StoredFile]:

        input_files = (
            values(column("filename"), column("content"), column("file_hash"))
            .data(
                [
                    (
                        file.filename,
                        file.content,
                        file.hash,
                    )
                    for file in files
                ]
            )
            .cte("input_files")
        )

        inserting_stmt = (
            select(
                input_files.c["filename"],
                input_files.c["file_hash"],
                input_files.c["content"],
            )
            .outerjoin(File, File.file_hash == input_files.c["file_hash"])
            .where(File.id.is_(None))
        )

        stmt = (
            insert(File)
            .from_select(
                [
                    "filename",
                    "file_hash",
                    "content",
                ],
                inserting_stmt,
            )
            .returning(File)
        )
        result = self.session.scalars(stmt).all()

        def to_stored_file(file: File) -> StoredFile:
            return StoredFile(file.id, file.filename, file.file_hash)

        return map(to_stored_file, result)

    def get_by_ids(self, ids: Iterable[int]) -> Sequence[File]:
        return self.session.scalars(select(File).where(File.id.in_(ids))).all()

    def find_by_names(self, names: Sequence[str]) -> Sequence[File]:
        """order is not guanranteed"""

        stmt = select(File).where(File.filename.in_(names))
        files = self.session.scalars(stmt)
        return files.all()


type PartitionId = int
type TextSpanIndex = int


@dataclass(frozen=True)
class ExtractedSpan:
    start: int
    end: int
    content: str


class TextSpanRepo:
    def __init__(self, session: Session):
        self.session = session

    def get_text_span_file_content(
        self, id_index_pairs: Sequence[tuple[PartitionId, TextSpanIndex]]
    ) -> Generator[ExtractedSpan, None, None]:
        stmt = (
            select(TextSpan.start, TextSpan.end, File.content)
            .join(TextSpan.partition)
            .join(Partition.file)
            .where(tuple_(TextSpan.partition_id, TextSpan.idx).in_(id_index_pairs))
        )
        result = self.session.execute(stmt).all()
        return (ExtractedSpan(*res._tuple()) for res in result)


class EmbeddingRepo:
    def __init__(self, session: Session):
        self.session = session

    def list_by_partition(self, partition_id: int) -> Sequence[EmbeddingSet]:
        stmt = select(EmbeddingSet).filter_by(partition_id=partition_id)
        return self.session.scalars(stmt).all()

    def find_by_partition_and_model(
        self,
        partition_id: int,
        model: str,
    ) -> EmbeddingSet | None:
        stmt = select(EmbeddingSet).filter_by(partition_id=partition_id, model=model)
        return self.session.scalars(stmt).one_or_none()

    def add(self, embedding_set: EmbeddingSet) -> None:
        self.session.add(embedding_set)
