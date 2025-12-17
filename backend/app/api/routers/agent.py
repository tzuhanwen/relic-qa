from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.domain.context import Context
from app.container import get_container
from app.services.agent import invoke_agent

from ..payloads import LLMPayload
from ..deps import get_context, get_db

router = APIRouter()


class AgentResponse(BaseModel):
    reply: str


@router.post("", response_model=AgentResponse)
async def ask_agent(
    payload: LLMPayload,
    context: Annotated[Context, Depends(get_context)],
    db: Annotated[Session, Depends(get_db)],
) -> AgentResponse:
    container = get_container()
    response = await invoke_agent(payload.query, context, container.agent, db)
    return AgentResponse(reply=response)
