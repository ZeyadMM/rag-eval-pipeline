# Retrieval benchmark

Does each stage of the pipeline earn its place? This compares BM25, dense, hybrid, and hybrid + re-ranking on the same 48 questions.

```bash
python benchmark/run_benchmark.py              # all systems (downloads ~180 MB of models)
python benchmark/run_benchmark.py --bm25-only  # no models, runs in seconds
python benchmark/run_benchmark.py --chunk-size 120
```

GitHub Actions runs it at 200 and 120 words per chunk on every pull request that touches retrieval. You can also start it from the **Actions** tab: *retrieval benchmark* -> *Run workflow*.

## Data

- **Documents:** 24 Python Enhancement Proposals (about 110,000 words, 656 chunks at the default size). They are real technical documents, they overlap in topic, and each one is in the public domain or CC0. `prepare_corpus.py` records the exact source commit.
- **Questions:** 48, two per document.
  - 24 **keyword** questions use the document's own terms, such as `pyvenv.cfg` or `own_gil`.
  - 24 **paraphrase** questions describe the same kind of fact in everyday words.

## How a label works

Each question stores the exact passage that answers it, not a chunk number. A chunk counts as relevant if it contains the whole passage. Passages are at most 30 words, the same as the chunk overlap, so at least one chunk always contains the full passage. This means the labels stay valid when the chunk size changes, and a test checks that.

## Metrics

- **Recall@k:** share of questions whose answer is in the top k. Each question has one answer, so this is also the hit rate.
- **MRR@10:** 1 divided by the rank of the first correct chunk, averaged. Finding it first scores 1, second scores 0.5.
- **95% interval:** paired bootstrap over questions. 48 questions is a small set, so small gaps between systems can be luck. If the interval includes 0, the benchmark cannot tell the two apart.

## Limits

- The questions were drafted with an AI assistant. A test confirms that every answer passage exists in the right document, but it cannot judge whether a question is well written.
- Keyword questions share words with the documents by design. BM25 already gets all of them in the top 3, so only the paraphrase questions leave room for improvement there.
- A chunk that answers a question in other words, without the labelled passage, is counted as a miss.
- It measures retrieval only, not the quality of the final answers.
