"""Mini hybrid RAG: chunk -> BM25 + dense -> RRF -> prompt -> LLM, with a retrieval eval."""

import math
import re
from collections import Counter

import numpy as np


# ---------- 1. Chunking: sliding window of max_words words with overlap ----------
def chunk_text(text, doc_id, max_words=120, overlap=20):
    if not 0 <= overlap < max_words:
        raise ValueError("need 0 <= overlap < max_words")
    words, chunks = text.split(), []
    start = 0
    while start < len(words):
        piece = words[start : start + max_words]
        chunks.append(
            {"id": f"{doc_id}#{len(chunks)}", "doc": doc_id, "text": " ".join(piece)}
        )
        if start + max_words >= len(words):
            break
        start += max_words - overlap
    return chunks


# ---------- 2. BM25 from scratch ----------
def tokenize(s):
    return re.findall(r"\w+", s.lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.toks = [tokenize(d) for d in docs]
        self.k1, self.b = k1, b
        self.avgdl = sum(map(len, self.toks)) / max(len(self.toks), 1) or 1  # no empty-corpus crash
        df = Counter(t for doc in self.toks for t in set(doc))
        n = len(self.toks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(doc) for doc in self.toks]

    def scores(self, query):
        q = tokenize(query)
        out = np.zeros(len(self.toks))
        for i, (tf, doc) in enumerate(zip(self.tf, self.toks)):
            norm = self.k1 * (1 - self.b + self.b * len(doc) / self.avgdl)
            out[i] = sum(
                self.idf.get(t, 0) * tf[t] * (self.k1 + 1) / (tf[t] + norm)
                for t in q
                if t in tf
            )
        return out


# ---------- 3. Dense retrieval (any encoder with .encode(list[str]) -> array) ----------
class DenseIndex:
    def __init__(self, docs, encoder):
        self.encoder = encoder
        self.emb = self._norm(encoder.encode(docs)) if docs else np.zeros((0, 0))

    @staticmethod
    def _norm(m):
        m = np.asarray(m, dtype=np.float32)
        return m / np.linalg.norm(m, axis=1, keepdims=True).clip(1e-9)

    def scores(self, query):
        if not len(self.emb):
            return np.zeros(0)
        return self.emb @ self._norm(self.encoder.encode([query]))[0]  # cosine similarity


# ---------- 4. Hybrid retriever with Reciprocal Rank Fusion ----------
class HybridRetriever:
    def __init__(self, chunks, encoder):
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        self.bm25 = BM25(texts)
        self.dense = DenseIndex(texts, encoder)

    def search(self, query, k=5, pool=20, rrf_k=60):
        fused = {}
        bm25, dense = self.bm25.scores(query), self.dense.scores(query)
        # A zero BM25 score means no word matched, so it earns no fusion points.
        rankings = (
            [i for i in np.argsort(bm25)[::-1] if bm25[i] > 0],
            np.argsort(dense)[::-1],
        )
        for ranking in rankings:
            for rank, idx in enumerate(ranking[:pool]):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [self.chunks[i] | {"score": round(fused[i], 4)} for i in best]


# ---------- 5. Prompt + generation ----------
def build_prompt(question, hits):
    context = "\n\n".join(f"[{h['id']}] {h['text']}" for h in hits)
    return (
        "Answer using ONLY the context below. Cite chunk ids like [doc#0]. "
        "If the answer is not in the context, say 'Not found in the documents.'\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


def generate(prompt):
    import anthropic  # pip install anthropic; needs ANTHROPIC_API_KEY

    client = anthropic.Anthropic()
    msg = client.beta.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=16000,  # thinking counts toward this limit
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # retry on another model if the request is refused
        messages=[{"role": "user", "content": prompt}],
    )
    if msg.stop_reason == "refusal":
        raise RuntimeError("The model declined to answer this request.")
    return "".join(block.text for block in msg.content if block.type == "text")


# ---------- 6. Retrieval evaluation ----------
def recall_at_k(retriever, labelled, k=3):
    hits = sum(
        any(h["doc"] == gold for h in retriever.search(q, k=k)) for q, gold in labelled
    )
    return hits / len(labelled)


if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer("BAAI/bge-small-en-v1.5")

    # Offline stand-in if you want to run without downloading a model:
    # import zlib
    #
    # class TrigramEncoder:
    #     def encode(self, texts, dim=512):
    #         out = np.zeros((len(texts), dim))
    #         for i, t in enumerate(texts):
    #             t = f" {t.lower()} "
    #             for j in range(len(t) - 2):
    #                 out[i, zlib.crc32(t[j : j + 3].encode()) % dim] += 1
    #         return out
    # encoder = TrigramEncoder()

    docs = {
        "refunds": (
            "Refunds are issued within 14 days of purchase.\n\n"
            "After 14 days customers get store credit only."
        ),
        "shipping": (
            "Standard shipping takes 3 to 5 business days.\n\n"
            "Express shipping arrives next day for orders before 2 pm."
        ),
        "errors": (
            "Error ERR_0x89 means the payment token expired.\n\n"
            "Ask the customer to re-enter their card."
        ),
        "security": "Two-factor authentication is required for all admin accounts.",
    }
    chunks = [
        c for d, t in docs.items() for c in chunk_text(t, d, max_words=40, overlap=5)
    ]
    r = HybridRetriever(chunks, encoder)
    for h in r.search("what does ERR_0x89 mean?", k=2):
        print(h["id"], h["score"], h["text"][:60])
    labelled = [
        ("how long do refunds take", "refunds"),
        ("next day delivery", "shipping"),
        ("ERR_0x89", "errors"),
        ("2FA for admins", "security"),
    ]
    print(
        "recall@1:",
        recall_at_k(r, labelled, k=1),
        " recall@3:",
        recall_at_k(r, labelled, k=3),
    )
    print(build_prompt("What does ERR_0x89 mean?", r.search("ERR_0x89", k=1))[:200])
