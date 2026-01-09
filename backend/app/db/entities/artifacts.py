from __future__ import annotations
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    DateTime,
    ForeignKey,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ..base import Base

if TYPE_CHECKING:
    from .context import Source, Tenant


class Datastore(Base):
    __tablename__ = "datastore"

    id: Mapped[int] = mapped_column(primary_key=True)

    tenant_id: Mapped[int] = mapped_column(ForeignKey("tenant.id", ondelete="CASCADE"))

    name: Mapped[str] = mapped_column(nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    tenant: Mapped[Tenant] = relationship(back_populates="datastores")
    files: Mapped[list[File]] = relationship(back_populates="datastore")

    __table_args__ = (
        UniqueConstraint("tenant_id", "name", name="uq_item_tenant_name"),
    )


class File(Base):
    __tablename__ = "file"

    id: Mapped[int] = mapped_column(primary_key=True)

    datastore_id: Mapped[int] = mapped_column(ForeignKey("datastore.id"))
    source_id: Mapped[int] = mapped_column(ForeignKey("source.id"))

    message_id: Mapped[str] = mapped_column()
    sender_id: Mapped[str] = mapped_column(nullable=False)

    filename: Mapped[str] = mapped_column(nullable=False)
    file_hash: Mapped[str] = mapped_column(nullable=False, unique=True)
    # mime_type: Mapped[str] = mapped_column()
    # size_bytes: Mapped[int] = mapped_column()

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    datastore: Mapped[Datastore] = relationship(back_populates="files")
    source: Mapped[Source] = relationship(back_populates="files")

    def __repr__(self):
        return f"<File id={self.id} name={self.filename}>"
