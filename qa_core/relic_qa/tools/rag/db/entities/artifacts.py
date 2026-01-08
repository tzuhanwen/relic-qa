from __future__ import annotations
from datetime import datetime

from sqlalchemy import (
    DateTime,
    ForeignKey,
    JSON,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ..base import Base


class File(Base):
    __tablename__ = "file"

    id: Mapped[int] = mapped_column(primary_key=True)

    file_hash: Mapped[str] = mapped_column(nullable=False, unique=True)
    filename: Mapped[str] = mapped_column(nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # mime_type: Mapped[str] = mapped_column()
    # size_bytes: Mapped[int] = mapped_column()

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    partitions: Mapped[list[Partition]] = relationship(
        back_populates="file", cascade="all, delete-orphan"
    )

    def __repr__(self):
        return f"<File id={self.id} name={self.filename}>"


class Partition(Base):
    __tablename__ = "partition"

    id: Mapped[int] = mapped_column(primary_key=True)

    file_id: Mapped[int] = mapped_column(
        ForeignKey("file.id", ondelete="CASCADE"),
        nullable=False,
    )

    method: Mapped[str] = mapped_column(String(50))
    # e.g. "fixed_size", "semantic", "code_ast"

    config: Mapped[dict] = mapped_column(JSON)
    # e.g. {"chunk_size": 512, "overlap": 64}

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    file: Mapped[File] = relationship(back_populates="partitions")
    embedding_sets: Mapped[list[EmbeddingSet]] = relationship(
        back_populates="partition", cascade="all, delete-orphan"
    )
    spans: Mapped[list[TextSpan]] = relationship(
        back_populates="partition",
        cascade="all, delete-orphan",
    )


class EmbeddingSet(Base):
    __tablename__ = "embedding_set"

    id: Mapped[int] = mapped_column(primary_key=True)

    partition_id: Mapped[int] = mapped_column(
        ForeignKey("partition.id", ondelete="CASCADE")
    )

    model: Mapped[str] = mapped_column(nullable=False)
    vector_store: Mapped[str] = mapped_column(nullable=False)

    partition: Mapped[Partition] = relationship(back_populates="embedding_sets")


class TextSpan(Base):
    __tablename__ = "text_span"

    id: Mapped[int] = mapped_column(primary_key=True)

    partition_id: Mapped[int] = mapped_column(
        ForeignKey("partition.id", ondelete="CASCADE"), nullable=False
    )

    idx: Mapped[int] = mapped_column(nullable=False)
    start: Mapped[int] = mapped_column(nullable=False)
    end: Mapped[int] = mapped_column(nullable=False)

    partition: Mapped[Partition] = relationship(back_populates="spans")

    def __repr__(self):
        return f"<Chunk partition_id={self.partition_id} idx={self.idx}>"
