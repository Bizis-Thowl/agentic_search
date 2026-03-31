"""Hybrid loop: agent-picked crawl → FAISS → grounded answer."""

from __future__ import annotations

from openai import OpenAI

from agent_crawler.agent import decide_next_urls
from agent_crawler.config import (
    AGENT_MODEL,
    CHAT_MODEL,
    DEFAULT_MAX_STEPS,
    DEFAULT_MAX_URLS_PER_STEP,
    DEFAULT_RETRIEVAL_K,
    EMBEDDING_MODEL,
    openai_client,
)
from agent_crawler.crawler import fetch_page
from agent_crawler.rag import VectorStore, answer_question, chunk_text


def _normalize_seed(url: str) -> str:
    u = url.strip()
    if not u.startswith(("http://", "https://")):
        u = "https://" + u
    return u


def hybrid_search(
    question: str,
    start_url: str,
    client: OpenAI | None = None,
    *,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_urls_per_step: int = DEFAULT_MAX_URLS_PER_STEP,
    retrieval_k: int = DEFAULT_RETRIEVAL_K,
    agent_model: str | None = None,
    embed_model: str | None = None,
    chat_model: str | None = None,
    verbose: bool = True,
) -> str:
    """
    Crawl starting from `start_url` for `max_steps` rounds, letting the agent
    choose next pages from discovered same-origin links. Build a vector index
    from all fetched text, then answer with RAG.
    """
    client = client or openai_client()
    start = _normalize_seed(start_url)
    visited: set[str] = set()
    to_visit: list[str] = [start]

    embed = embed_model or EMBEDDING_MODEL
    store = VectorStore(client, embed_model=embed)

    for step in range(max_steps):
        if not to_visit:
            if verbose:
                print("No further URLs to visit; stopping early.")
            break
        if verbose:
            print(f"\n--- Step {step + 1}/{max_steps} ---")

        next_round: list[str] = []
        step_urls = list(to_visit)[:max_urls_per_step]

        for url in step_urls:
            if url in visited:
                continue
            if verbose:
                print(f"Visiting: {url}")
            visited.add(url)

            text, links = fetch_page(url)

            chunks = chunk_text(text)
            if chunks:
                store.add(chunks)

            picked = decide_next_urls(
                client,
                question,
                list(visited),
                url,
                links,
                model=agent_model or AGENT_MODEL,
            )
            for p in picked:
                if p not in visited and p not in next_round:
                    next_round.append(p)

        to_visit = next_round

    relevant = store.search(question, k=retrieval_k)
    return answer_question(
        client,
        question,
        relevant,
        model=chat_model or CHAT_MODEL,
    )
