"""Compare BM25, dense and hybrid retrieval on the SciFact dev claims.

Get the data:
    curl -LO https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz
    tar -xzf data.tar.gz
Run:
    python evaluate.py data            # all three methods
    python evaluate.py data --bm25     # keyword search only, no model download
"""

import json
import sys
from pathlib import Path

import numpy as np

from RAG import BM25, HybridRetriever, chunk_text

KS = (1, 3, 10)


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def unique_docs(chunks):
    """Document ids in order of each document's best-ranked chunk."""
    return list(dict.fromkeys(c["doc"] for c in chunks))


def report(name, rankings, gold):
    hit = {k: np.mean([bool(g & set(r[:k])) for r, g in zip(rankings, gold)]) for k in KS}
    mrr = np.mean(
        [next((1 / i for i, d in enumerate(r[:10], 1) if d in g), 0) for r, g in zip(rankings, gold)]
    )
    print(f"{name:7}" + "".join(f"  hit@{k} {hit[k]:.3f}" for k in KS) + f"  MRR@10 {mrr:.3f}")


def main(data_dir, bm25_only):
    corpus = load(Path(data_dir) / "corpus.jsonl")
    chunks = [
        c
        for d in corpus
        for c in chunk_text(f"{d['title']} {' '.join(d['abstract'])}", str(d["doc_id"]))
    ]
    # Only claims with at least one labelled evidence abstract can be scored.
    claims = [c for c in load(Path(data_dir) / "claims_dev.jsonl") if c["evidence"]]
    queries = [c["claim"] for c in claims]
    gold = [set(c["evidence"]) for c in claims]
    print(f"{len(corpus)} documents, {len(chunks)} chunks, {len(claims)} claims")

    if bm25_only:
        retriever, bm25 = None, BM25([c["text"] for c in chunks])
    else:
        from sentence_transformers import SentenceTransformer

        retriever = HybridRetriever(chunks, SentenceTransformer("BAAI/bge-small-en-v1.5"))
        bm25 = retriever.bm25

    def ranked(index, q):
        return unique_docs(chunks[i] for i in np.argsort(index.scores(q))[::-1][:100])

    report("BM25", [ranked(bm25, q) for q in queries], gold)
    if retriever:
        report("Dense", [ranked(retriever.dense, q) for q in queries], gold)
        # k=40 keeps every fused chunk (two rankings of pool=20).
        report("Hybrid", [unique_docs(retriever.search(q, k=40)) for q in queries], gold)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--bm25"]
    main(args[0] if args else "data", "--bm25" in sys.argv)
