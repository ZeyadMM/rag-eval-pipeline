# Retrieval benchmark results

48 questions, 24 documents, 656 chunks (200 words, 30 overlap). Measured 2026-12-31 on Linux aarch64, Python 3.13.18.

## Overall

| System | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | Median latency |
|---|---|---|---|---|---|---|
| BM25 | 0.50 | 0.65 | 0.71 | 0.71 | 0.58 | 1 ms |

## Recall@3 by question type

| System | Keyword questions | Paraphrased questions |
|---|---|---|
| BM25 | 1.00 | 0.29 |

## Questions BM25 missed in the top 3 (17)

- `q04` (paraphrase, pep-0440): We moved from year-based release numbers to 1.0 and the new release now sorts as older. How do we fix that? *First hit: rank 16*
- `q06` (paraphrase, pep-0518): How do I know which section name my linter is allowed to use in the shared project settings file? *First hit: not in top 20*
- `q10` (paraphrase, pep-0668): Why is it risky to install a library for everyone on my Linux machine with pip? *First hit: rank 4*
- `q12` (paraphrase, pep-0723): How can a single-file program list the third-party libraries it needs? *First hit: not in top 20*
- `q16` (paraphrase, pep-0616): Why does stripping letters from the start of some text remove more than I asked for? *First hit: not in top 20*
- `q20` (paraphrase, pep-0544): What is annoying about having to declare that a class can be looped over or has a length? *First hit: not in top 20*
- `q22` (paraphrase, pep-0604): Is there a shorter way to say that a function argument may be a number or nothing at all? *First hit: not in top 20*
- `q24` (paraphrase, pep-0655): What was the clumsy old way to describe a dictionary where only some entries may be left out? *First hit: not in top 20*
- `q28` (paraphrase, pep-0492): What happens if I call an async function and forget to wait for its result? *First hit: rank 20*
- `q32` (paraphrase, pep-0684): What small group of objects can several isolated copies of Python safely share without extra work? *First hit: rank 5*
- `q34` (paraphrase, pep-0703): What fact about how threads touch data makes a cheaper way of tracking object lifetimes possible? *First hit: not in top 20*
- `q36` (paraphrase, pep-0557): All my objects end up sharing one list. How do I give each new object its own empty list? *First hit: rank 4*
- `q38` (paraphrase, pep-0572): If I save a value while building a list in one line, can I still read it on the next line? *First hit: rank 11*
- `q40` (paraphrase, pep-0584): When I combine two mappings that share a key, whose value is kept? *First hit: not in top 20*
- `q42` (paraphrase, pep-0618): Why is walking through two lists side by side dangerous when one of them is shorter? *First hit: not in top 20*
- `q46` (paraphrase, pep-0594): Which old built-in tool for scrambling login credentials was dropped because its methods are unsafe? *First hit: rank 19*
- `q48` (paraphrase, pep-0615): Where does Python get regional clock rules on a computer whose operating system does not supply them? *First hit: rank 18*
