import os

from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

EMBEDDER_MODEL = os.getenv("EMBEDDER_MODEL")
if EMBEDDER_MODEL is None:
    raise RuntimeError("env parameters need to be set")


model = SentenceTransformer(EMBEDDER_MODEL)


class EmbedRequest(BaseModel):
    texts: list[str]


class EmbedResponse(BaseModel):
    embeddings: list[list[float]]


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest):
    result = model.encode(req.texts)
    return EmbedResponse(embeddings=result.tolist())
