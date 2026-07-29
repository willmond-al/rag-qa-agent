"""
main.py

FastAPI app exposing the Moby Dick RAG agent as a REST endpoint.

Local dev:
    uvicorn main:app --reload

Production (Render):
    uvicorn main:app --host 0.0.0.0 --port $PORT
"""

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()  # reads .env locally; Render injects real env vars in production

from rag_pipeline import answer_question  # noqa: E402  (must load env first)

app = FastAPI(title="Moby Dick RAG Agent")

ALLOWED_ORIGINS = os.environ.get(
    "ALLOWED_ORIGINS", "https://www.willmondal.com"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Query(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(query: Query):
    return answer_question(query.question)