"""
main.py

FastAPI app exposing the Moby Dick RAG agent as a REST endpoint.

Local dev:
    uvicorn main:app --reload

Production (Render):
    uvicorn main:app --host 0.0.0.0 --port $PORT
"""

import os

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

load_dotenv()  # reads .env locally; Render injects real env vars in production

from rag_pipeline import answer_question  # noqa: E402  (must load env first)

app = FastAPI(title="Moby Dick RAG Agent")

# --- rate limiting: this is a public demo endpoint calling a paid LLM API,
# so cap requests per IP to avoid runaway cost from abuse or bots. ---
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

ALLOWED_ORIGINS = os.environ.get(
    "ALLOWED_ORIGINS", "https://www.willmondal.com,http://localhost:3000"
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
@limiter.limit("10/minute")
def ask(request: Request, query: Query):
    return answer_question(query.question)