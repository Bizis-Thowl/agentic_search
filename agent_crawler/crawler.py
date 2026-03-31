"""Fetch pages and extract clean text + same-origin link candidates."""

from __future__ import annotations

from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from agent_crawler.config import HTTP_TIMEOUT
MAX_TEXT_CHARS = 20000


def _same_origin(a: str, b: str) -> bool:
    pa, pb = urlparse(a), urlparse(b)
    return (pa.scheme, pa.netloc.lower()) == (pb.scheme, pb.netloc.lower())


def discover_links(page_url: str, soup: BeautifulSoup) -> list[str]:
    """Collect absolute same-origin URLs from anchors (fragments stripped)."""
    seen: set[str] = set()
    out: list[str] = []
    for tag in soup.find_all("a", href=True):
        href = tag["href"].strip()
        if not href or href.startswith(("#", "javascript:", "mailto:")):
            continue
        absolute = urljoin(page_url, href)
        parsed = urlparse(absolute)
        if parsed.scheme not in ("http", "https"):
            continue
        clean = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
        if parsed.query:
            clean += f"?{parsed.query}"
        if not _same_origin(page_url, clean):
            continue
        if clean in seen:
            continue
        seen.add(clean)
        out.append(clean)
    return out


def fetch_page(url: str, timeout: float = HTTP_TIMEOUT) -> tuple[str, list[str]]:
    """
    Return (plain_text, same_origin_links) or ("", []) on failure.
    """
    try:
        headers = {
            "User-Agent": "AgentCrawler/1.0 (documentation research; +https://github.com/)"
        }
        r = requests.get(url, timeout=timeout, headers=headers)
        r.raise_for_status()
        html = r.text
    except Exception:
        return "", []

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.extract()

    links = discover_links(url, soup)
    text = soup.get_text(separator=" ")
    text = " ".join(text.split())
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS]
    return text, links
