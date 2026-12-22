# Mini hybrid RAG

A small retrieval-augmented generation pipeline in one file, [`RAG.py`](RAG.py):

```
documents -> chunk -> BM25 + dense embeddings -> Reciprocal Rank Fusion -> prompt -> Claude
```

## Setup

Requires Python 3.9 or later.

```bash
pip install numpy sentence-transformers anthropic
```

The first run downloads the `BAAI/bge-small-en-v1.5` embedding model from Hugging Face.
`anthropic` is only needed if you call `generate()`.

## Run the demo

```bash
python RAG.py
```

The demo indexes four short sample documents, then prints:

1. the top two chunks for an error-code query,
2. retrieval recall@1 and recall@3 on four labelled questions,
3. the start of the generated prompt.

It does not call an LLM, so no API key is needed.

## Use it on your own text

```python
from sentence_transformers import SentenceTransformer
from RAG import HybridRetriever, build_prompt, chunk_text

docs = {"refunds": "Refunds are issued within 14 days of purchase."}
chunks = [c for doc_id, text in docs.items() for c in chunk_text(text, doc_id)]

retriever = HybridRetriever(chunks, SentenceTransformer("BAAI/bge-small-en-v1.5"))
hits = retriever.search("how long do refunds take?", k=3)
print(build_prompt("How long do refunds take?", hits))
```

Any object with an `encode(list_of_strings)` method that returns a 2-D array works as the encoder.

## How it works

| Step | Function or class | Notes |
|---|---|---|
| Chunking | `chunk_text` | Sliding window of `max_words` (120) words with `overlap` (20). Paragraph breaks are not preserved. |
| Keyword search | `BM25` | Written from scratch, `k1=1.5`, `b=0.75`. Tokens are `a-z`, `0-9` and `_`. |
| Semantic search | `DenseIndex` | Cosine similarity over normalized embeddings. |
| Fusion | `HybridRetriever.search` | Each ranking's top `pool` (20) chunks score `1 / (rrf_k + rank)`, with `rrf_k=60` and `rank` starting at 1. |
| Prompt | `build_prompt` | Tells the model to answer only from the context and cite chunk ids. |
| Generation | `generate` | Calls the Anthropic API. See the known issues below. |
| Evaluation | `recall_at_k` | Share of questions whose expected document appears in the top `k` chunks. |

## Calling Claude

`generate(prompt)` needs Anthropic credentials:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

It does not work as written yet (first known issue).

## Known issues

- `generate()` sends `temperature=0`, which `claude-sonnet-5-5` rejects with a 400 error. It also reads `content[0].text`, but the first block can be a thinking block.
- `chunk_text` never finishes if `overlap >= max_words`, and memory use can grow until the process is killed.
- BM25 chunks with a score of zero (no matching word) still receive fusion points.
- An empty corpus raises `ZeroDivisionError`.
- Text outside `a-z`, `0-9` and `_` is ignored by keyword search.
- The evaluation is a four-question smoke test, not a measure of retrieval quality.
