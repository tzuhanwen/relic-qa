from fastapi import APIRouter, Depends, HTTPException, Response, Body
from pydantic import BaseModel
from sqlalchemy.orm import Session

from relic_qa.tools.rag import DownloadableFile

from app.errors import UnsupportedSource
from app.container import AppContainer, get_container
from app.services.file import list_datastore_filenames, record_files
from app.services.resource import ChromaResolution, ContextWithDatastore

from ..deps import get_chroma_resolution, get_db, get_datastore
from ..payloads import SourcePayload

router = APIRouter()


@router.post("/list")
async def list_filenames(
    payload: SourcePayload = Body(), db: Session = Depends(get_db)
) -> list[str]:
    filenames = await list_datastore_filenames(payload, db)
    return list(filenames)


class FilesPayload(BaseModel):
    source: SourcePayload
    files: list[DownloadableFile]


@router.post("/process")
async def process_files(
    payload: FilesPayload,
    db: Session = Depends(get_db),
    container: AppContainer = Depends(get_container),
    context: ContextWithDatastore = Depends(get_datastore),
    chroma: ChromaResolution = Depends(get_chroma_resolution),
) -> Response:

    source = payload.source
    message_id = str(source.message_id) if source.message_id is not None else None

    try:
        is_success = await record_files(
            payload.files,
            message_id,
            str(source.author_id),
            context.datastore,
            chroma,
            db,
            container.rag,
        )

    except UnsupportedSource as e:
        raise HTTPException(400, f"invalid source type `{e.source}`")

    if is_success:
        return Response(status_code=200)

    raise HTTPException(400, f"failed")
