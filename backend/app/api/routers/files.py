from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, Body
from sqlalchemy.orm import Session

from app.errors import UnsupportedSource
from app.services.file import FilesPayload, process_file_urls, list_datastore_filenames

from ..deps import get_db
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
    payload: FilesPayload, db: Session = Depends(get_db)
) -> Response:

    try:
        is_success = await process_file_urls(payload, db)
    except UnsupportedSource as e:
        raise HTTPException(400, f"invalid source type `{e.source}`")

    if is_success:
        return Response(status_code=200)

    raise HTTPException(400, f"failed")
