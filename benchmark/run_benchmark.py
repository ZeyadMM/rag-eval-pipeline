"""Measure retrieval quality: BM25 vs dense vs hybrid vs hybrid + re-ranking.

    python benchmark/run_benchmark.py              # all systems (downloads 2 models)
    python benchmark/run_benchmark.py --bm25-only  # no models, runs in seconds

It uses the same functions as the API (rag_engine.py), so it measures the real
pipeline and not a copy of it. Results go to benchmark/results/.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from metrics import (first_relevant_rank, is_relevant, markdown_table,  # noqa: E402
                     paired_bootstrap, reciprocal_ranks, summarise)
from rag_engine import HybridSearchEngine  # noqa: E402

POOL = 20       # candidates kept before re-ranking: what the API uses for top_k <= 6
API_TOP_K = 3   # the API's default top_k

Ranker = Callable[[str], List[int]]


# ------------------------------------------------------------------ data
def load_questions() -> List[Dict[str, Any]]:
    with open(HERE / "questions.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus() -> List[Dict[str, Any]]:
    docs = []
    for path in sorted((HERE / "corpus").glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        docs.append({"id": path.stem, "title": text.partition("\n")[0], "text": text})
    return docs


class _NoEncoder:
    """Stands in for the embedding model in --bm25-only mode."""

    def encode(self, texts, **_):
        return np.zeros((len(texts), 1), dtype=np.float32)


def make_engine(bm25_only: bool, model: str, reranker: str) -> HybridSearchEngine:
    if not bm25_only:
        engine = HybridSearchEngine(model, reranker)
        if engine.reranker is None:
            raise SystemExit("The re-ranker did not load, so 'hybrid + re-rank' would be mislabelled. Stopping.")
        return engine
    engine = HybridSearchEngine.__new__(HybridSearchEngine)  # skip loading models
    engine.encoder, engine.reranker, engine.bm25 = _NoEncoder(), None, None
    engine.documents, engine.embeddings = [], np.empty((0, 1), dtype=np.float32)
    return engine


# ------------------------------------------------------------------ systems
def build_systems(engine: HybridSearchEngine, bm25_only: bool) -> Dict[str, Ranker]:
    def sparse(q: str):
        return engine._sparse_search(engine.bm25, q, POOL)

    def dense(queries: List[str]):
        return engine._dense_search(engine.encoder, engine.embeddings, queries, POOL)

    def ids(ranked) -> List[int]:
        return [i for i, _ in ranked]

    def fuse(queries: List[str]) -> List[int]:
        lists = dense(queries) + [sparse(q) for q in queries]
        return ids(engine.reciprocal_rank_fusion(lists, k=60)[:POOL])

    def rerank(query: str, candidates: List[int]) -> List[int]:
        scores = engine.reranker.predict([[query, engine.documents[i]["text"]] for i in candidates])
        order = sorted(range(len(candidates)), key=lambda j: float(scores[j]), reverse=True)
        return [candidates[j] for j in order]

    systems: Dict[str, Ranker] = {"BM25": lambda q: ids(sparse(q))}
    if not bm25_only:
        systems.update({
            "Dense": lambda q: ids(dense([q])[0]),
            "Hybrid (RRF)": lambda q: fuse([q]),
            "Hybrid + query expansion": lambda q: fuse(engine.rewrite_query(q)),
            "Hybrid + re-rank": lambda q: rerank(q, fuse([q])),
            "Full pipeline (expansion + re-rank)": lambda q: rerank(q, fuse(engine.rewrite_query(q))),
        })
    return systems


COMPARISONS = [  # (new system, compared with, what the row tells you)
    ("Hybrid (RRF)", "BM25", "Does adding dense search help?"),
    ("Hybrid (RRF)", "Dense", "Does adding BM25 help?"),
    ("Hybrid + re-rank", "Hybrid (RRF)", "Is the cross-encoder worth its time?"),
    ("Full pipeline (expansion + re-rank)", "Hybrid + re-rank", "Does rule-based expansion help?"),
]


# ------------------------------------------------------------------ run
def label(engine: HybridSearchEngine, questions: List[Dict[str, Any]]) -> List[set]:
    """Find the relevant chunks for each question. Fails loudly on a broken label."""
    relevant = []
    for q in questions:
        hits = {i for i, d in enumerate(engine.documents)
                if d["parent_id"] == q["doc"] and is_relevant(d["text"], q["evidence"])}
        if not hits:
            raise SystemExit(f"{q['id']}: no chunk contains the evidence. Keep evidence no longer than the overlap.")
        relevant.append(hits)
    return relevant


def run(systems: Dict[str, Ranker], questions, relevant) -> Tuple[Dict[str, list], Dict[str, float], Dict[str, list]]:
    ranks: Dict[str, list] = {}
    latency: Dict[str, float] = {}
    tops: Dict[str, list] = {}
    for name, ranker in systems.items():
        ranker(questions[0]["question"])  # warm-up, not timed
        ranks[name], tops[name], times = [], [], []
        for q, rel in zip(questions, relevant):
            t0 = time.perf_counter()
            ranked = ranker(q["question"])
            times.append((time.perf_counter() - t0) * 1000)
            ranks[name].append(first_relevant_rank(ranked, rel))
            tops[name].append(ranked[:API_TOP_K])
        latency[name] = float(np.median(times))
    return ranks, latency, tops


def check_matches_api(engine: HybridSearchEngine, questions, tops) -> int:
    """Count questions where the benchmark's full pipeline differs from hybrid_retrieve()."""
    async def api_top(q: str) -> List[str]:
        docs, _, _ = await engine.hybrid_retrieve(q, top_k=API_TOP_K)
        return [d["id"] for d in docs]

    return sum(asyncio.run(api_top(q["question"])) != [engine.documents[i]["id"] for i in top]
               for q, top in zip(questions, tops))


def truncated_share(engine: HybridSearchEngine) -> Tuple[float, int]:
    """Share of chunks longer than the embedding model can read (the rest is cut off)."""
    limit = int(engine.encoder.max_seq_length)
    lengths = [len(engine.encoder.tokenizer(d["text"], truncation=False)["input_ids"]) for d in engine.documents]
    return float(np.mean([n > limit for n in lengths])), limit


def report(result: Dict[str, Any], ranks: Dict[str, list], questions) -> str:
    names = list(ranks)
    metric_names = ["recall@1", "recall@3", "recall@5", "recall@10", "mrr@10"]
    parts = [
        "# Retrieval benchmark results", "",
        f"{result['questions']} questions, {result['documents']} documents, {result['chunks']} chunks "
        f"({result['chunk_size']} words, {result['overlap']} overlap). Measured {result['date']} on {result['machine']}.",
        "", "## Overall", "",
        markdown_table(
            ["System"] + [m.capitalize().replace("Mrr", "MRR") for m in metric_names] + ["Median latency"],
            [[n] + [f"{result['overall'][n][m]:.2f}" for m in metric_names] + [f"{result['latency_ms'][n]:.0f} ms"]
             for n in names]),
        "", "## Recall@3 by question type", "",
        markdown_table(
            ["System", "Keyword questions", "Paraphrased questions"],
            [[n] + [f"{result['by_type'][n][t]['recall@3']:.2f}" for t in ("keyword", "paraphrase")] for n in names]),
    ]
    if result["comparisons"]:
        parts += ["", "## Is the difference real?", "",
                  "Change in MRR@10 with a 95% paired bootstrap interval. If it includes 0, "
                  "this question set cannot tell the two apart.", "",
                  markdown_table(["Question", "New", "Compared with", "Change", "95% interval", "Clear?"],
                                 [[c["asks"], c["new"], c["base"], f"{c['change']:+.3f}",
                                   f"{c['low']:+.3f} to {c['high']:+.3f}",
                                   "yes" if c["low"] > 0 or c["high"] < 0 else "no"]
                                  for c in result["comparisons"]])]
    last = names[-1]
    missed = [(q, r) for q, r in zip(questions, ranks[last]) if r is None or r > API_TOP_K]
    parts += ["", f"## Questions {last} missed in the top {API_TOP_K} ({len(missed)})", ""]
    parts += [f"- `{q['id']}` ({q['type']}, {q['doc']}): {q['question']} "
              f"*First hit: {'rank ' + str(r) if r else 'not in top ' + str(POOL)}*" for q, r in missed] or ["None."]
    if "truncated_share" in result:
        parts += ["", f"Chunks longer than the embedding model's {result['token_limit']}-token limit: "
                      f"{result['truncated_share']:.0%}. Dense search never sees the end of those chunks, "
                      "so try a smaller `--chunk-size` if this is high."]
    if "api_mismatches" in result:
        parts += ["", f"Check against the API's own `hybrid_retrieve()`: {result['api_mismatches']} of "
                      f"{result['questions']} questions gave a different top {API_TOP_K}."]
    return "\n".join(parts) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bm25-only", action="store_true", help="skip everything that needs a model")
    ap.add_argument("--chunk-size", type=int, default=200)
    ap.add_argument("--overlap", type=int, default=30)
    ap.add_argument("--model", default="all-MiniLM-L6-v2")
    ap.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()

    questions, corpus = load_questions(), load_corpus()
    engine = make_engine(args.bm25_only, args.model, args.reranker)
    print(f"Indexing {len(corpus)} documents...")
    engine.add_documents(corpus, chunk_size=args.chunk_size, overlap=args.overlap)
    relevant = label(engine, questions)

    ranks, latency, tops = run(build_systems(engine, args.bm25_only), questions, relevant)
    types = [q["type"] for q in questions]
    result: Dict[str, Any] = {
        "date": time.strftime("%Y-%m-%d"),
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "questions": len(questions), "documents": len(corpus), "chunks": len(engine.documents),
        "chunk_size": args.chunk_size, "overlap": args.overlap, "pool": POOL,
        "embedding_model": None if args.bm25_only else args.model,
        "reranker": None if args.bm25_only else args.reranker,
        "overall": {n: summarise(r) for n, r in ranks.items()},
        "by_type": {n: {t: summarise([x for x, y in zip(r, types) if y == t]) for t in ("keyword", "paraphrase")}
                    for n, r in ranks.items()},
        "latency_ms": latency,
        "comparisons": [],
        "first_relevant_rank": {q["id"]: {n: ranks[n][i] for n in ranks} for i, q in enumerate(questions)},
    }
    for new, base, asks in COMPARISONS:
        if new in ranks and base in ranks:
            change, low, high = paired_bootstrap(reciprocal_ranks(ranks[new]), reciprocal_ranks(ranks[base]))
            result["comparisons"].append(
                {"asks": asks, "new": new, "base": base, "change": change, "low": low, "high": high})
    if not args.bm25_only:
        result["truncated_share"], result["token_limit"] = truncated_share(engine)
        result["api_mismatches"] = check_matches_api(engine, questions, tops["Full pipeline (expansion + re-rank)"])

    args.out.mkdir(parents=True, exist_ok=True)
    stem = "bm25_only" if args.bm25_only else "results"
    (args.out / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    text = report(result, ranks, questions)
    (args.out / f"{stem}.md").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
