from pydantic import BaseModel, field_validator
from yarl import URL


class EmbedderConfig(BaseModel):
    url: URL
    model_name: str | None = None


class LLMConfig(BaseModel):
    model_name: str
    api_key: str | None = None
    temperature: float | None = 0.1

    @field_validator("temperature", mode="before")
    def temperature_set_default(cls, v) -> float | None:
        if v is None:
            return cls.model_fields["temperature"].default
        return v


class AgentConfig(BaseModel):
    embedder: EmbedderConfig
    rag_validator: LLMConfig
    llm: LLMConfig
    vector_db_url: str
