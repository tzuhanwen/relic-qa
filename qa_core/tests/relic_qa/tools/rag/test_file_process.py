from unittest.mock import patch

import httpx
import pytest
from sqlalchemy.orm import Session

from relic_qa.tools.rag.file.ingest import ingest_downloadable_files
from backend.app.api.payloads import DiscordSource, FilePayload

fake_url = "https://fake.file"

fake_file = b"from fake_module import fake_fn\n\nprint('foo')"


def handler(request: httpx.Request) -> httpx.Response:
    assert request.url == fake_url

    return httpx.Response(
        status_code=200,
        content=fake_file,
        headers={"Content-Type": "application/octet-stream"},
    )


transport = httpx.MockTransport(handler)
client = httpx.AsyncClient(transport=transport)

source = DiscordSource(
    source_type="discord",
    guild_id=1,
    channel_id=10,
    author_id=100,
    message_id=1000,
)
file = FilePayload(
    filename="temp.py",
    url=fake_url,
    content_type=None,
)
payload = FilesPayload(source=source, files=[file])


@pytest.mark.asyncio
async def test_process_file(db: Session):

    await ingest_downloadable_files(payload, db, client)
