import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

from relic_qa.configs import EmbedderConfig, LLMConfig


class Config(BaseModel):
    embedder: EmbedderConfig
    rag_validator: LLMConfig
    llm: LLMConfig
    db_url: str
    vector_db_url: str
    save_dir: Path


def load_config() -> Config:

    load_dotenv(override=False)

    llm_api_key = os.getenv("LLM_API_KEY")
    save_dir = Path(os.getenv("SAVE_DIR"))

    db_url = save_dir / "backend.db"

    envs = {
        "embedder": {
            "url": os.getenv("EMBEDDER_URL"),
            "model_name": os.getenv("EMBEDDER_MODEL"),
        },
        "rag_validator": {
            "model_name": "llama-3.1-8b-instant",
            "api_key": llm_api_key,
        },
        "llm": {
            "model_name": "meta-llama/llama-4-scout-17b-16e-instruct",
            "api_key": llm_api_key,
        },
        "db_url": f"sqlite:///{db_url}",
        "vector_db_url": os.getenv("VECTOR_DB_URL"),
        "save_dir": save_dir,
    }

    return Config.model_validate(envs)
