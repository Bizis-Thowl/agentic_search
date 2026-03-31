"""LLM agent: chooses which URLs to visit next from real candidates."""

from __future__ import annotations

import json
import re

from openai import OpenAI

from agent_crawler.config import AGENT_MODEL


def _parse_url_list(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return [str(u).strip() for u in data if str(u).strip()]
        if isinstance(data, dict) and "urls" in data:
            return [str(u).strip() for u in data["urls"] if str(u).strip()]
    except json.JSONDecodeError:
        pass
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group())
            if isinstance(data, list):
                return [str(u).strip() for u in data if str(u).strip()]
        except json.JSONDecodeError:
            pass
    return []


def decide_next_urls(
    client: OpenAI,
    question: str,
    visited_urls: list[str],
    current_url: str | None,
    candidate_urls: list[str],
    *,
    model: str = AGENT_MODEL,
    max_urls: int = 3,
) -> list[str]:
    """
    Ask the model to pick up to `max_urls` URLs from `candidate_urls`
    that are most likely to answer the question. Never returns URLs not in candidates.
    """
    unvisited = [u for u in candidate_urls if u not in set(visited_urls)]
    if not unvisited:
        return []

    prompt = f"""You are a browsing agent for documentation websites.

User question: {question}

Already visited URLs:
{visited_urls}

Current page URL: {current_url or "(none)"}

Candidate URLs to consider (only these may be chosen):
{unvisited}

Pick up to {max_urls} URLs from the candidate list that are most likely to contain
information to answer the question. Prefer deeper documentation paths over generic home pages.

Respond with a JSON object only, no markdown, in this exact form:
{{"urls": ["url1", ...]}}
"""

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    raw = (response.choices[0].message.content or "").strip()
    picked = _parse_url_list(raw)
    allowed = set(unvisited)
    result = [u for u in picked if u in allowed][:max_urls]
    return result
