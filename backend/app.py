from fastapi import FastAPI
from pydantic import BaseModel
from relic_qa.qa_chain import load_qa_chain


class LLMPayload(BaseModel):
    query: str


qa = load_qa_chain()

app = FastAPI()


@app.get("/")
def root():
    return {"status": "ok"}


@app.post("/llm")
def llm(payload: LLMPayload):

    # answer = qa.invoke(payload.query)
    answer = qa.invoke(payload.query)
    return {"reply": answer}
