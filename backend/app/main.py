from fastapi import FastAPI
from .routers import invoke_agent
from .routers.files import router as files_router

app = FastAPI()


@app.get("/")
def root():
    return {"status": "ok"}


app.post("/agent")(invoke_agent)
app.include_router(files_router, prefix="/files")
