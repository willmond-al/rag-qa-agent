"""
rag_pipeline.py

Core RAG logic for the Moby Dick Q&A agent.
Loads a pre-built FAISS index from disk (built in the notebook) rather
than re-embedding on every startup.

Model-agnostic by design: swap ChatOpenAI for another LangChain chat
model (e.g. Qwen, Claude) without touching the retrieval logic below.
"""

import os

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
OPENAI_API_BASE = os.environ.get("OPENAI_API_BASE")  # optional, e.g. course proxy
FAISS_INDEX_PATH = os.environ.get("FAISS_INDEX_PATH", "faiss_index")
RETRIEVER_K = int(os.environ.get("RETRIEVER_K", "6"))

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_API_BASE,
)

# allow_dangerous_deserialization is required because loading a FAISS
# index unpickles data - fine here since it's a file you built yourself.
vectorstore = FAISS.load_local(
    FAISS_INDEX_PATH,
    embeddings,
    allow_dangerous_deserialization=True,
)

retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_K})

llm = ChatOpenAI(
    model="gpt-4o",
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_API_BASE,
    temperature=0,
    max_tokens=300,
)

prompt = ChatPromptTemplate.from_template(
    """Answer only using the context below. If the answer isn't in the context, say you don't know.

Context:
{context}

Question: {question}
Answer:"""
)


def answer_question(question: str) -> dict:
    """
    Given a user question, retrieve relevant Moby Dick passages and
    generate a grounded answer with source citations.
    """
    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)
    messages = prompt.format_messages(context=context, question=question)
    response = llm.invoke(messages)

    return {
        "answer": response.content,
        "sources": [
            {
                "content": d.page_content[:300],
                "metadata": d.metadata,
            }
            for d in docs
        ],
    }