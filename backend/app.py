from fastapi import FastAPI
from pydantic import BaseModel
from relic_qa.qa_chain import load_qa_chain


class LLMPayload(BaseModel):
    query: str


app = FastAPI()


@app.get("/")
def root():
    return {"status": "ok"}


@app.post("/llm")
async def llm(payload: LLMPayload):

    qa = load_qa_chain("relic")
    # answer = qa.invoke(payload.query)
    answer = qa.invoke([payload.query])
    return {"reply": answer}
