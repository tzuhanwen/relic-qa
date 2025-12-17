from dataclasses import dataclass

from pydantic import BaseModel
from sqlalchemy.orm import Session


@dataclass
class AgentContext:
    tenant: str
    database: str
    db: Session
