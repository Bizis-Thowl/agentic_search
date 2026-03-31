"""Hybrid agent + crawler + RAG for documentation Q&A."""

from . import config  # noqa: F401 — loads .env on import

__all__ = ["hybrid_search", "config"]


def __getattr__(name: str):
    if name == "hybrid_search":
        from .hybrid import hybrid_search

        return hybrid_search
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
