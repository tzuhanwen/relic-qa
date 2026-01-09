from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.container import AppContainer, get_container
from app.services.agent import invoke_agent

from app.services.resource import ChromaResolution

from ..payloads import LLMPayload
from ..deps import get_container, get_db, get_chroma_resolution

router = APIRouter()


class AgentResponse(BaseModel):
    reply: str


@router.post("", response_model=AgentResponse)
async def ask_agent(
    payload: LLMPayload,
    container: Annotated[AppContainer, Depends(get_container)],
    chroma_resolution: Annotated[ChromaResolution, Depends(get_chroma_resolution)],
) -> AgentResponse:

    response = await invoke_agent(payload.query, chroma_resolution, container.agent)
    return AgentResponse(reply=response)
