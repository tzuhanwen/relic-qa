from contextlib import asynccontextmanager
from fastapi import FastAPI

from .api.routers import agent_router, files_router
from .container import setup_container


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_container()
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/")
def root():
    return {"status": "ok"}


app.include_router(agent_router, prefix="/agent")
app.include_router(files_router, prefix="/files")
