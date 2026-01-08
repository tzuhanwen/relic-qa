from fastapi import APIRouter, Depends, HTTPException, Response, Body
from sqlalchemy.orm import Session

from app.errors import UnsupportedSource
from app.container import AppContainer, get_container
from app.services.file import (
    FilesPayload,
    FileIndexerResources,
    process_file_urls,
    list_datastore_filenames,
)
from app.services.resource import ChromaResolution

from ..deps import get_db, get_chroma
from ..payloads import SourcePayload

router = APIRouter()


@router.post("/list")
async def list_filenames(
    payload: SourcePayload = Body(), db: Session = Depends(get_db)
) -> list[str]:
    filenames = await list_datastore_filenames(payload, db)
    return list(filenames)


@router.post("/process")
async def process_files(
    payload: FilesPayload,
    db: Session = Depends(get_db),
    chroma: ChromaResolution = Depends(get_chroma),
    container: AppContainer = Depends(get_container),
) -> Response:

    indexer_resources = FileIndexerResources(db, chroma.datastore, chroma.collections)

    try:
        is_success = await process_file_urls(
            payload, container.httpx, indexer_resources
        )
    except UnsupportedSource as e:
        raise HTTPException(400, f"invalid source type `{e.source}`")

    if is_success:
        return Response(status_code=200)

    raise HTTPException(400, f"failed")
