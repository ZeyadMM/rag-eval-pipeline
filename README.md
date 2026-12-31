# RAG Pipeline with Hybrid Search, Re-ranking and Evaluation

A small, readable Retrieval-Augmented Generation (RAG) backend built with **FastAPI**. It retrieves with **dense + BM25 hybrid search**, fuses results with **Reciprocal Rank Fusion**, re-ranks with a **cross-encoder**, streams answers over **Server-Sent Events**, and can score each answer with **NLI-based faithfulness** and two heuristic metrics.

I built this to learn how the pieces of a modern RAG system fit together. The [Limitations](#limitations) section says plainly what is and isn't production-ready.

![Evaluating an unsupported claim via the /docs page: NLI faithfulness is ~0](docs/demo.png)

*The `/api/evaluate` endpoint scoring a deliberately false answer. The NLI check gives faithfulness 0.0001, while answer relevance is still 0.47 because the answer is on topic. That gap is why faithfulness is a separate metric.*

## Architecture

```mermaid
flowchart LR
    Q[User query] --> R[Rule-based query expansion]
    R --> D[Dense search<br/>MiniLM embeddings]
    R --> S[Sparse search<br/>BM25]
    D --> F[Reciprocal Rank Fusion<br/>across all queries]
    S --> F
    F --> X[Cross-encoder re-rank]
    X --> L[LLM, streamed via SSE]
    L --> E[Optional evaluation]
```

| File | Responsibility |
|---|---|
| `rag_engine.py` | Chunking, hybrid retrieval, query expansion, RRF, re-ranking, incremental ingestion |
| `evaluator.py` | Faithfulness (NLI), answer relevance, context precision |
| `main.py` | FastAPI app, SSE streaming, LLM providers (mock / OpenAI) |
| `tests/` | Model-free unit tests (chunking, RRF, claim splitting, mock behaviour, benchmark metrics and labels) |
| `scripts/smoke_test.py` | End-to-end check of the faithfulness metric against a running server |
| `benchmark/` | Labelled questions and a script that measures recall@k and MRR for each retrieval stage |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py                      # http://localhost:8000  (docs at /docs)
```

The first run downloads three models (MiniLM ~90 MB, MS MARCO cross-encoder ~90 MB, DeBERTa NLI ~700 MB).

Try it:

```bash
# Streamed answer (add "evaluate": true to also score it; it is slow, so it is opt-in)
curl -N -X POST localhost:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "How does hybrid search work?", "top_k": 3, "evaluate": true}'

# Add your own documents (same id = replace)
curl -X POST localhost:8000/api/ingest -H "Content-Type: application/json" \
  -d '{"documents": [{"id": "faq1", "title": "FAQ", "text": "Your long text here..."}]}'
```

Set `OPENAI_API_KEY` (and optionally `OPENAI_MODEL`) to use a real LLM. Without it the app uses a **mock LLM** (see limitations).

Run tests: `pip install -r requirements-dev.txt && pytest` (no model downloads needed).

With the server running, `python scripts/smoke_test.py` checks end to end that a supported claim scores high on faithfulness and an unsupported one scores low.

## Retrieval benchmark

48 labelled questions over 24 real documents (656 chunks). Half use the document's own words and half are paraphrased. [How it works](benchmark/README.md).

| System | Recall@3, all | Recall@3, keyword | Recall@3, paraphrased | MRR@10 |
|---|---|---|---|---|
| BM25 baseline | 0.65 | 1.00 | 0.29 | 0.58 |

BM25 finds every keyword question but fewer than a third of the paraphrased ones. That gap is what dense search and re-ranking have to close. To measure them, run `python benchmark/run_benchmark.py` or start the *retrieval benchmark* workflow in the Actions tab.

## Design decisions

- **Hybrid retrieval**: dense vectors catch meaning and synonyms; BM25 catches exact IDs and rare terms. Zero-score BM25 results are dropped so non-matches don't earn fusion credit.
- **RRF over score blending**: dense cosine and BM25 scores live on different scales; ranks don't.
- **Multi-query fusion**: every expanded query produces dense and sparse ranked lists, and all of them are fused (the RAG-Fusion idea).
- **Cross-encoder re-ranking**: cheap retrieval casts a wide net (up to 20 candidates), the slower cross-encoder picks the final `top_k`.
- **Event loop hygiene**: encoding, re-ranking, ingestion and evaluation run in `asyncio.to_thread`. Queries are embedded in one batch.
- **Incremental, upserting ingestion**: only new chunks are embedded; re-ingesting an `id` replaces its old chunks. Index state is swapped atomically so concurrent searches stay consistent.
- **Evaluation reads the model's labels** (`id2label`) to find the NLI "entailment" column instead of hard-coding an index. Output includes `faithfulness_method` / `context_precision_method` so you can see which code path produced a score.
- **Streaming**: SSE with `Cache-Control: no-cache` and `X-Accel-Buffering: no`; errors are sent as an event, and `[DONE]` is always sent. TTFT is measured from request start (includes retrieval).

## Limitations

1. **The default LLM is a mock.** It returns canned answers chosen by keywords in the *question* and never reads the retrieved text. Evaluation scores in mock mode are not meaningful. Use a real LLM to evaluate quality.
2. **Query "rewriting" is rule-based**: a few hardcoded keyword expansions tuned to the demo corpus plus a stopword-stripped query. It is not LLM-based rewriting or HyDE.
3. **Metrics are heuristics.** Faithfulness is NLI-based (each claim checked against each chunk; best chunk counts). Answer relevance (MiniLM cosine + keyword overlap) and the no-ground-truth context precision (rank-weighted cosine) are proxies, not RAGAS, and are uncalibrated (0.4-0.7 is typical for relevant pairs). Context precision is only "real" if you pass `ground_truth_contexts`.
4. **In-memory index.** Restarting loses all documents; the demo corpus is re-indexed at startup. A vector database is the next step for persistence and scale.
5. **The retrieval benchmark is small.** 48 questions can show large differences between systems, not small ones. Chunk size, `top_k` and the RRF constant are still untuned defaults.
6. **No auth or rate limiting**, and CORS defaults to localhost (override with `ALLOWED_ORIGINS`).
7. **Single process.** BM25 is rebuilt in full on each ingestion (cheap for small corpora, not for millions of chunks).

## Roadmap

- [x] Small labelled eval set + recall@k / MRR script
- [ ] Publish the dense, hybrid and re-ranking results, then tune chunk size
- [ ] LLM-based query rewriting, compared against the rule-based version
- [ ] Persistent vector store (Qdrant / pgvector)
- [ ] Embedding cache, auth, rate limiting
- [ ] Simple web UI for the SSE stream
