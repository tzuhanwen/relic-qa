import hashlib
from dataclasses import dataclass
from typing import Iterable, Sequence

from sqlalchemy import (
    column,
    insert,
    literal,
    null,
    or_,
    select,
    values,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.domain.context import TenantContext

from .entities.artifacts import Datastore, File
from .entities.context import Tenant, Source


class TenantRepo:
    def __init__(self, session: Session):
        self.session = session

    def get_or_create(self, name: str) -> tuple[Tenant, bool]:
        # try:
        tenant = self.session.scalar(select(Tenant).where(Tenant.name == name))
        if tenant:
            return tenant, False

        tenant = Tenant(name=name)
        self.session.add(tenant)

        try:
            self.session.flush()
            return tenant, True
        except IntegrityError:
            self.session.rollback()
            tenant = self.session.scalar(select(Tenant).where(Tenant.name == name))
            assert tenant is not None
            return tenant, False


class SourceRepo:

    def __init__(self, session: Session):
        self.session = session

    def find_by_platform_and_group_id(
        self, platform: str, group_id: str
    ) -> Source | None:

        stmt = select(Source).where(
            or_(
                Source.platform == platform,
                Source.group_id == group_id,
            )
        )

        result = self.session.scalars(stmt).one_or_none()
        return result


class DatastoreRepo:

    def __init__(self, session: Session):
        self.session = session

    def get_or_create(self, name: str, tenant_context: TenantContext) -> Datastore:

        datastore = self.get_by_and_name_tenant(name, tenant_context.id)
        if datastore is not None:
            return datastore

        datastore = Datastore(tenant_id=tenant_context.id, name=name)
        self.session.add(datastore)
        self.session.flush()

        return datastore

    def get_by_and_name_tenant(self, name: str, tenant_id: int) -> Datastore | None:
        stmt = select(Datastore).where(
            Datastore.tenant_id == tenant_id,
            Datastore.name == name,
        )
        res = self.session.scalars(stmt).one_or_none()
        return res


@dataclass
class FileSpec:
    filename: str
    hash: str


class FileRepo:

    def __init__(self, session: Session):
        self.session = session

    def insert_files_ignore_duplicates(
        self,
        files: Sequence[FileSpec],
        datastore: Datastore,
        message_id: str | None,
        sender_id: str,
    ) -> Sequence[int]:

        input_files = (
            values(column("filename"), column("file_hash"))
            .data(
                [
                    (
                        file.filename,
                        file.hash,
                    )
                    for file in files
                ]
            )
            .cte("input_files")
        )

        inserting_stmt = (
            select(
                literal(datastore.id),
                Source.id,
                null() if message_id is None else literal(message_id),
                literal(sender_id),
                input_files.c["filename"],
                input_files.c["file_hash"],
            )
            .join(Source, Source.tenant_id == datastore.tenant_id)
            .outerjoin(File, File.file_hash == input_files.c["file_hash"])
            .where(File.id.is_(None))
        )

        res = self.session.scalars(inserting_stmt).all()
        print(f"{res=}")

        stmt = (
            insert(File)
            .from_select(
                [
                    "datastore_id",
                    "source_id",
                    "message_id",
                    "sender_id",
                    "filename",
                    "file_hash",
                ],
                inserting_stmt,
            )
            .returning(File.id)
        )
        result = self.session.scalars(stmt)
        return result.all()

    def get_by_ids(self, ids: Iterable[int]) -> Sequence[File]:
        return self.session.scalars(select(File).where(File.id.in_(ids))).all()

    def find_by_names(self, names: Sequence[str]) -> Sequence[File]:
        """order is not guanranteed"""

        stmt = select(File).where(File.filename.in_(names))
        files = self.session.scalars(stmt)
        return files.all()

    def list_by_datastore(
        self, datastore_id: int, offset: int = 0, limit: int = 50
    ) -> Sequence[File]:

        stmt = (
            select(File)
            .where(File.datastore_id == datastore_id)
            .order_by(File.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return self.session.scalars(stmt).all()
