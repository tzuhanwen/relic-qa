from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from sqlalchemy.orm import Session
from sqlalchemy import select, values, column, literal

from app.db.entities import File, Tenant, Datastore, Source


fake_url = "https://fake.file"


@pytest.mark.asyncio
async def test_process_file(db: Session):

    with db.begin():
        source = Source(
            platform="unknown platform",
            group_id="fake group",
        )
        datastore = Datastore(name="base")
        tenant = Tenant(name="User")
        tenant.datastores.append(datastore)
        tenant.sources.append(source)
        db.add(tenant)
        db.flush()

        file = File(
            source_id=source.id,
            datastore_id=datastore.id,
            message_id=20,
            sender_id=50,
            filename="fake.py",
            file_hash="abcd1234",
            content="foo123",
        )
        db.add(file)
        db.flush()

    with db.begin():

        input_files = (
            values(column("filename"), column("file_hash"))
            .data(
                [
                    ("duplicated.py", file.file_hash),
                    ("unique.py", "aaaa1111"),
                ]
            )
            .cte("input_files")
        )

        inserting_stmt = (
            select(
                input_files.c["filename"],
                input_files.c["file_hash"],
            )
            .outerjoin(File, File.file_hash == input_files.c["file_hash"])
            .where(File.id.is_(None))
        )

        res = db.scalars(inserting_stmt).all()

        print(res)
