"""End-to-end smoke test. Start the server first (python main.py), then run:
    python scripts/smoke_test.py
Checks that the NLI faithfulness metric ranks a supported claim above an unsupported one.
"""
import sys

import httpx

BASE = "http://localhost:8000"
CONTEXT = ["Hybrid search combines dense vector retrieval (semantic embeddings) "
           "with sparse keyword retrieval (BM25)."]
QUERY = "What does hybrid search combine?"


def faithfulness(answer: str) -> dict:
    r = httpx.post(f"{BASE}/api/evaluate", timeout=120, json={
        "query": QUERY, "answer": answer, "retrieved_contexts": CONTEXT})
    r.raise_for_status()
    return r.json()["metrics"]


def main() -> int:
    true_m = faithfulness("Hybrid search combines dense vector retrieval with sparse BM25 keyword retrieval.")
    false_m = faithfulness("Hybrid search combines image generation with blockchain mining techniques.")
    print(f"supported claim   : faithfulness={true_m['faithfulness']} ({true_m['faithfulness_method']})")
    print(f"unsupported claim : faithfulness={false_m['faithfulness']} ({false_m['faithfulness_method']})")

    ok = (true_m["faithfulness_method"] == "nli"
          and true_m["faithfulness"] > 0.7
          and false_m["faithfulness"] < 0.3)
    print("PASS" if ok else "FAIL: faithfulness is not separating true from false claims")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
