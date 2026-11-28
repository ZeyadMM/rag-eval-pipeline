"""RAG evaluation: NLI faithfulness, answer relevance, context precision.

All scores are heuristics. Read the `*_method` fields in the output to know
which code path produced each number.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from rag_engine import STOPWORDS, tokenize


def softmax_if_logits(arr: Any) -> np.ndarray:
    """Return probabilities. If rows already look like probabilities, leave them alone."""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if np.all(arr >= 0) and np.allclose(arr.sum(axis=1), 1.0, atol=1e-3):
        return arr
    e = np.exp(arr - arr.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def split_claims(answer: str, min_words: int = 4) -> List[str]:
    """Split on sentence boundaries (not on the '.' inside '0.4'); drop tiny fragments."""
    answer = answer.strip()
    if not answer:
        return []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()]
    claims = [s for s in sentences if len(s.split()) >= min_words]
    return claims or [answer]


def find_entailment_index(nli_model: Any) -> Optional[int]:
    """Ask the model which output column is 'entailment' instead of guessing."""
    try:
        id2label = nli_model.model.config.id2label
    except AttributeError:
        return None
    for idx, label in id2label.items():
        if "entail" in str(label).lower():
            return int(idx)
    return None


class RAGEvaluator:
    def __init__(self, shared_encoder: Optional[Any] = None,
                 nli_model: str = "cross-encoder/nli-deberta-v3-base"):
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.encoder = shared_encoder or SentenceTransformer("all-MiniLM-L6-v2")

        self.nli_model = None
        self.entail_idx: Optional[int] = None
        print(f"Loading NLI model: {nli_model}...")
        try:
            model = CrossEncoder(nli_model)
            idx = find_entailment_index(model)
            if idx is None:
                raise ValueError("could not determine the entailment label index")
            self.nli_model, self.entail_idx = model, idx
            print(f"NLI ready (entailment column = {idx}).")
        except Exception as e:  # noqa: BLE001
            print(f"Warning: NLI unavailable ({e}); faithfulness will use a weaker similarity fallback.")

    # ---------------------------------------------------------------- helpers
    def _embed(self, texts: List[str]) -> np.ndarray:
        return self.encoder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)

    # ---------------------------------------------------------------- metrics
    def evaluate_context_precision(
        self, query: str, retrieved_contexts: List[str],
        ground_truth_contexts: Optional[List[str]] = None,
    ) -> Tuple[float, str]:
        if not retrieved_contexts:
            return 0.0, "none"

        if ground_truth_contexts:
            gt = set(ground_truth_contexts)
            precisions, hits = [], 0
            for i, ctx in enumerate(retrieved_contexts):
                if ctx in gt:
                    hits += 1
                    precisions.append(hits / (i + 1))
            return (float(np.mean(precisions)) if precisions else 0.0), "ground_truth"

        # Proxy (NOT real RAGAS): rank-weighted query/context cosine similarity.
        emb = self._embed([query] + retrieved_contexts)
        sims = np.clip(emb[1:] @ emb[0], 0.0, None)
        weights = 1.0 / np.arange(1, len(retrieved_contexts) + 1)
        return float((sims * weights).sum() / weights.sum()), "similarity_proxy"

    def evaluate_answer_relevance(self, query: str, answer: str) -> float:
        if not answer.strip():
            return 0.0
        emb = self._embed([query, answer])
        sim = max(0.0, float(emb[0] @ emb[1]))

        q_terms = set(tokenize(query)) - STOPWORDS
        overlap = len(q_terms & set(tokenize(answer))) / max(len(q_terms), 1)
        return float(min(1.0, 0.7 * sim + 0.3 * min(1.0, overlap)))

    def evaluate_faithfulness(self, answer: str, retrieved_contexts: List[str]) -> Tuple[float, str]:
        claims = split_claims(answer)
        if not claims or not retrieved_contexts:
            return 0.0, "none"

        if self.nli_model is not None:
            try:
                # Each claim is checked against each chunk separately (premises stay short
                # enough to avoid truncation); a claim is supported if ANY chunk entails it.
                pairs = [[ctx, claim] for claim in claims for ctx in retrieved_contexts]
                probs = softmax_if_logits(self.nli_model.predict(pairs))
                entail = probs[:, self.entail_idx].reshape(len(claims), len(retrieved_contexts))
                return float(entail.max(axis=1).mean()), "nli"
            except Exception as e:  # noqa: BLE001
                print(f"NLI prediction failed ({e}); using similarity fallback.")

        # Weak fallback: best cosine similarity of each claim to any chunk.
        emb = self._embed(claims + retrieved_contexts)
        sims = emb[: len(claims)] @ emb[len(claims):].T
        return float(np.clip(sims.max(axis=1), 0.0, 1.0).mean()), "similarity_fallback"

    def evaluate_run(
        self, query: str, answer: str, retrieved_contexts: List[str],
        ground_truth_contexts: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        precision, precision_method = self.evaluate_context_precision(
            query, retrieved_contexts, ground_truth_contexts)
        relevance = self.evaluate_answer_relevance(query, answer)
        faithfulness, faith_method = self.evaluate_faithfulness(answer, retrieved_contexts)
        overall = (precision + relevance + faithfulness) / 3.0

        return {
            "context_precision": round(precision, 4),
            "answer_relevance": round(relevance, 4),
            "faithfulness": round(faithfulness, 4),
            "overall_score": round(overall, 4),
            "context_precision_method": precision_method,
            "faithfulness_method": faith_method,
            "calibration_note": "Heuristic, uncalibrated scores. Relevance/precision use MiniLM cosine "
                                "(0.4-0.7 is typical for relevant pairs).",
        }
