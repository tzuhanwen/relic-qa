from __future__ import annotations
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import ForeignKey, DateTime, func
from sqlalchemy.orm import Mapped, relationship, mapped_column

from ..base import Base

if TYPE_CHECKING:
    from .artifacts import Datastore, File


class Tenant(Base):
    __tablename__ = "tenant"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(unique=True, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    sources: Mapped[list[Source]] = relationship(
        back_populates="tenant", cascade="all, delete-orphan"
    )
    datastores: Mapped[list[Datastore]] = relationship(back_populates="tenant")

    def __repr__(self):
        return f"<Tenant id={self.id}>"


class Source(Base):
    __tablename__ = "source"

    id: Mapped[int] = mapped_column(primary_key=True)

    tenant_id: Mapped[int] = mapped_column(
        ForeignKey("tenant.id", ondelete="CASCADE"), nullable=True
    )

    platform: Mapped[str] = mapped_column(
        nullable=False
    )  # discord / line / slack / ...
    group_id: Mapped[str] = mapped_column()

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    tenant: Mapped[Tenant] = relationship(back_populates="sources")
    files: Mapped[list[File]] = relationship(back_populates="source")

    def __repr__(self):
        return f"<Source platform={self.platform} channel={self.group_id}>"
