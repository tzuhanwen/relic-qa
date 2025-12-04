from fastapi import FastAPI
from .entrypoints import invoke_agent, process_files


app = FastAPI()


@app.get("/")
def root():
    return {"status": "ok"}


app.post("/agent")(invoke_agent)
app.post("/files")(process_files)
