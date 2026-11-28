import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from evaluator import RAGEvaluator
from rag_engine import HybridSearchEngine

logger = logging.getLogger("rag")
logging.basicConfig(level=logging.INFO)

search_engine: Optional[HybridSearchEngine] = None
evaluator: Optional[RAGEvaluator] = None
llm_provider: Optional["LLMProvider"] = None

DEFAULT_DOCUMENTS = [
    {
        "id": "doc_1",
        "title": "Hybrid Search Architecture",
        "text": "Hybrid search combines dense vector retrieval (semantic embeddings using models like all-MiniLM-L6-v2) with sparse keyword retrieval (BM25). Dense retrieval excels at capturing conceptual meaning and synonyms, while sparse retrieval ensures exact keyword matching for IDs, part numbers, and rare terms. Reciprocal Rank Fusion (RRF) is used to merge rankings from both retrieval methods without requiring score normalization.",
    },
    {
        "id": "doc_2",
        "title": "Query Rewriting and Expansion",
        "text": "Query rewriting addresses user query ambiguity and vocabulary mismatch by transforming a single user question into multiple expanded queries. Techniques include synonym injection, query decomposition, and hypothetical document embeddings (HyDE). This significantly boosts document recall across diverse user phrasings before hybrid retrieval.",
    },
    {
        "id": "doc_3",
        "title": "Cross-Encoder Re-ranking",
        "text": "Bi-encoders compute independent embeddings for queries and documents, allowing fast approximate nearest neighbor search (ANN). However, cross-encoders process query-document pairs together through deep attention layers, providing superior relevance scoring. In a production RAG pipeline, bi-encoders retrieve top-50 candidates, and a cross-encoder re-ranks them to select the top-5 most precise context chunks.",
    },
    {
        "id": "doc_4",
        "title": "RAG Evaluation Framework",
        "text": "Evaluating RAG systems requires measuring three core pillars: Faithfulness (whether generated answers are strictly grounded in retrieved context to prevent hallucinations), Answer Relevance (whether the response directly addresses the user intent), and Context Precision (whether retrieved context chunks are relevant and free from noise). Faithfulness is measured via NLI entailment checking.",
    },
    {
        "id": "doc_5",
        "title": "Latency Optimization Strategies",
        "text": "Production RAG requires sub-second response times. Latency optimization techniques include asynchronous retrieval pipelines, embedding caching in Redis, quantized vector indices (FP16/INT8), batching LLM generation requests, and streaming Server-Sent Events (SSE) to reduce Time to First Token (TTFT). CPU-bound operations like encoding and reranking must be offloaded to threadpools to avoid blocking the event loop.",
    },
    {
        "id": "doc_6",
        "title": "Streaming UI and Server-Sent Events",
        "text": "Streaming UIs enhance user perceived performance by rendering token-by-token generation in real-time. Using FastAPI StreamingResponse with text/event-stream allows continuous dispatch of status updates, retrieved citations, latency metrics, and evaluation scores upon completion.",
    },
]


# ----------------------------------------------------------------- LLM providers
class LLMProvider:
    async def generate_stream(self, prompt: str, max_tokens: int = 512) -> AsyncGenerator[str, None]:
        raise NotImplementedError
        yield  # pragma: no cover  (makes this an async generator)


class MockLLMProvider(LLMProvider):
    """
    Demo-only provider. Returns CANNED answers chosen by keywords in the *question*
    (not the context). It does NOT read the retrieved documents, so evaluation scores
    produced with it say nothing about real answer quality.
    """

    def __init__(self, token_delay_s: float = 0.03):
        self.token_delay_s = token_delay_s  # simulated generation speed

    @staticmethod
    def _question(prompt: str) -> str:
        return prompt.split("QUESTION:")[-1].split("ANSWER:")[0].strip().lower()

    async def generate_stream(self, prompt: str, max_tokens: int = 512) -> AsyncGenerator[str, None]:
        q = self._question(prompt)
        if "hybrid" in q or "bm25" in q:
            answer = "Hybrid search merges dense vector embeddings with sparse BM25 keyword matching using Reciprocal Rank Fusion (RRF), combining conceptual depth with exact keyword precision."
        elif any(w in q for w in ("evaluat", "faithfulness", "metric")):
            answer = "The three core RAG evaluation metrics are Faithfulness (NLI-based entailment checking to prevent hallucinations), Answer Relevance (semantic alignment with user intent), and Context Precision (rank-weighted relevance of retrieved chunks)."
        elif any(w in q for w in ("latency", "ttft", "speed")):
            answer = "Sub-second latency is achieved via asynchronous pipelines, threadpool offloading for CPU-bound encoding and reranking, Redis embedding caching, quantized indices (FP16/INT8), and SSE streaming for reduced Time to First Token (TTFT)."
        elif "rewrit" in q:
            answer = "Query rewriting expands user queries into multiple perspectives using synonym injection, keyword extraction, and HyDE-style hypothetical documents to maximize recall before retrieval."
        else:
            answer = "I cannot answer from the provided context."

        for word in answer.split(" "):
            yield word + " "
            await asyncio.sleep(self.token_delay_s)


class OpenAILLMProvider(LLMProvider):
    """OpenAI-compatible streaming provider. Requires OPENAI_API_KEY."""

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY environment variable required")

    async def generate_stream(self, prompt: str, max_tokens: int = 512) -> AsyncGenerator[str, None]:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream(
                "POST", "https://api.openai.com/v1/chat/completions", headers=headers, json=payload
            ) as resp:
                resp.raise_for_status()  # bad key / rate limit -> a visible error, not silence
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        delta = json.loads(data)["choices"][0]["delta"].get("content")
                    except (json.JSONDecodeError, KeyError, IndexError):
                        logger.warning("Skipping malformed stream chunk: %r", data[:200])
                        continue
                    if delta:
                        yield delta


def make_llm_provider() -> LLMProvider:
    if os.getenv("OPENAI_API_KEY"):
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        logger.info("Using OpenAILLMProvider (%s)", model)
        return OpenAILLMProvider(model=model)
    logger.warning("OPENAI_API_KEY not set: using MockLLMProvider (canned answers, demo only)")
    return MockLLMProvider()


# ----------------------------------------------------------------- app setup
@asynccontextmanager
async def lifespan(app: FastAPI):
    global search_engine, evaluator, llm_provider
    logger.info("Starting RAG system (loading models)...")
    search_engine = HybridSearchEngine()
    evaluator = RAGEvaluator(shared_encoder=search_engine.encoder)
    llm_provider = make_llm_provider()

    added, _ = search_engine.add_documents(DEFAULT_DOCUMENTS, chunk=True)
    logger.info("Indexed %d chunks from %d documents", added, len(DEFAULT_DOCUMENTS))
    yield
    logger.info("Shutting down RAG system")


app = FastAPI(title="RAG pipeline with hybrid search, re-ranking and evaluation",
              version="1.1.0", lifespan=lifespan)

allowed_origins = [o.strip() for o in os.getenv(
    "ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------------------------------------------- schemas
class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=20)


class ChatRequest(QueryRequest):
    evaluate: bool = Field(default=False, description="Run (slow) evaluation after generation.")


class EvalRequest(BaseModel):
    query: str
    answer: str
    retrieved_contexts: List[str]
    ground_truth_contexts: Optional[List[str]] = None


class DocumentIn(BaseModel):
    id: Optional[str] = None
    title: str = "Untitled"
    text: str = Field(min_length=1)
    metadata: Dict[str, Any] = {}


class IngestRequest(BaseModel):
    documents: List[DocumentIn] = Field(min_length=1)
    chunk: bool = True


class IngestResponse(BaseModel):
    chunks_added: int
    chunks_replaced: int
    total_chunks: int


# ----------------------------------------------------------------- helpers
def build_prompt(query: str, contexts: List[Dict[str, Any]]) -> str:
    context_text = "\n\n".join(f"[Source: {d['title']}] {d['text']}" for d in contexts)
    return f"""You are a precise technical assistant. Answer the question using ONLY the provided context.
If the context does not contain the answer, say "I cannot answer from the provided context."

CONTEXT:
{context_text}

QUESTION: {query}

ANSWER:"""


def sse(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


# ----------------------------------------------------------------- endpoints
@app.get("/")
def read_root():
    return {
        "status": "online",
        "chunks_indexed": len(search_engine.documents) if search_engine else 0,
        "llm_provider": type(llm_provider).__name__ if llm_provider else None,
    }


@app.post("/api/retrieve")
async def retrieve_endpoint(req: QueryRequest):
    docs, latency, rewritten = await search_engine.hybrid_retrieve(req.query, top_k=req.top_k)
    return {
        "query": req.query,
        "rewritten_queries": rewritten,
        "retrieved_documents": docs,
        "latency_breakdown_ms": latency,
    }


@app.post("/api/evaluate")
def evaluate_endpoint(req: EvalRequest):  # plain `def`: FastAPI runs it in a threadpool
    metrics = evaluator.evaluate_run(
        req.query, req.answer, req.retrieved_contexts, req.ground_truth_contexts)
    return {"query": req.query, "answer": req.answer, "metrics": metrics}


@app.post("/api/ingest", response_model=IngestResponse)
async def ingest_endpoint(req: IngestRequest):
    """Upsert documents (same `id` replaces old chunks). Only new chunks are embedded."""
    docs = [d.model_dump() for d in req.documents]
    added, replaced = await asyncio.to_thread(search_engine.add_documents, docs, req.chunk)
    if added == 0:
        raise HTTPException(status_code=400, detail="No non-empty documents provided")
    return IngestResponse(chunks_added=added, chunks_replaced=replaced,
                          total_chunks=len(search_engine.documents))


@app.post("/api/chat/stream")
async def chat_stream_endpoint(req: ChatRequest):
    """
    SSE stream: status -> retrieved docs + latency -> TTFT -> tokens -> (optional) evaluation.
    TTFT is measured from request start (so it includes retrieval).
    """

    async def event_generator():
        start = time.perf_counter()
        ttft_ms: Optional[float] = None
        try:
            yield sse({"status": "Retrieving...", "step": "retrieval"})
            docs, latency, rewritten = await search_engine.hybrid_retrieve(req.query, top_k=req.top_k)
            yield sse({"status": "Retrieved and re-ranked", "step": "retrieved",
                       "documents": docs, "rewritten_queries": rewritten, "latency": latency})

            prompt = build_prompt(req.query, docs)
            yield sse({"status": "Generating...", "step": "generation"})

            answer = ""
            async for token in llm_provider.generate_stream(prompt):
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - start) * 1000, 2)
                    yield sse({"ttft_ms": ttft_ms, "step": "ttft"})
                answer += token
                yield sse({"token": token, "full_answer": answer.strip(), "step": "streaming"})

            final: Dict[str, Any] = {"status": "Done", "step": "complete", "ttft_ms": ttft_ms}
            if req.evaluate:
                yield sse({"status": "Evaluating...", "step": "evaluation"})
                # CPU-heavy (DeBERTa): keep it off the event loop.
                final["evaluation"] = await asyncio.to_thread(
                    evaluator.evaluate_run, req.query, answer.strip(), [d["text"] for d in docs])
            final["total_latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
            yield sse(final)
        except Exception:  # noqa: BLE001
            logger.exception("Stream failed")
            # Generic message to the client; details stay in the server log.
            yield sse({"status": "Error: generation failed", "step": "error"})
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
