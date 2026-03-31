"""Chunking, embeddings, FAISS, and grounded answer generation."""

from __future__ import annotations

import numpy as np
import faiss
import tiktoken
from openai import OpenAI

from agent_crawler.config import CHAT_MODEL, CHUNK_TOKENS, EMBED_DIM, EMBEDDING_MODEL
# OpenAI embedding API batch limit is high; keep batches reasonable for memory
EMBED_BATCH = 64
# cl100k_base matches OpenAI embedding / GPT tokenization family
_CHUNK_ENCODING = "cl100k_base"


def chunk_text(text: str, chunk_tokens: int = CHUNK_TOKENS) -> list[str]:
    """Split text into token-sized chunks (better alignment with embeddings than raw words)."""
    if not text.strip():
        return []
    enc = tiktoken.get_encoding(_CHUNK_ENCODING)
    ids = enc.encode(text)
    chunks: list[str] = []
    for i in range(0, len(ids), chunk_tokens):
        chunks.append(enc.decode(ids[i : i + chunk_tokens]))
    return chunks


def embed_texts(
    client: OpenAI,
    texts: list[str],
    *,
    model: str = EMBEDDING_MODEL,
) -> list[list[float]]:
    if not texts:
        return []
    out: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i : i + EMBED_BATCH]
        resp = client.embeddings.create(model=model, input=batch)
        ordered = sorted(resp.data, key=lambda x: x.index)
        for item in ordered:
            out.append(item.embedding)
    return out


class VectorStore:
    def __init__(self, client: OpenAI, dim: int = EMBED_DIM, embed_model: str = EMBEDDING_MODEL):
        self.client = client
        self.embed_model = embed_model
        self.index = faiss.IndexFlatL2(dim)
        self.texts: list[str] = []

    def add(self, chunks: list[str]) -> None:
        if not chunks:
            return
        embeddings = embed_texts(self.client, chunks, model=self.embed_model)
        self.index.add(np.array(embeddings, dtype="float32"))
        self.texts.extend(chunks)

    def search(self, query: str, k: int = 5) -> list[str]:
        if not self.texts or self.index.ntotal == 0:
            return []
        k = min(k, len(self.texts))
        q_emb = embed_texts(self.client, [query], model=self.embed_model)[0]
        q = np.array([q_emb], dtype="float32")
        distances, indices = self.index.search(q, k)
        idxs = indices[0]
        return [self.texts[int(i)] for i in idxs if 0 <= int(i) < len(self.texts)]


def answer_question(
    client: OpenAI,
    question: str,
    context_chunks: list[str],
    *,
    model: str = CHAT_MODEL,
) -> str:
    if not context_chunks:
        return (
            "No page content was retrieved. Try a different base URL, increase browsing steps, "
            "or check that the site allows automated requests."
        )
    context = "\n\n---\n\n".join(context_chunks)
    prompt = f"""Answer the user question using ONLY the context below. If the context does not contain enough information, say so clearly and list what is missing.

Context:
{context}

Question:
{question}

At the end, add a short bullet list titled "Sources used (from context):" describing which parts of the context were most relevant (paraphrase, do not invent URLs not implied by the text)."""

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return (response.choices[0].message.content or "").strip()
