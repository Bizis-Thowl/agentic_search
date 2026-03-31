"""Load .env and expose configuration for OpenAI models and crawler settings."""

from __future__ import annotations

import os
import re
from pathlib import Path


def _project_root() -> Path:
    """Directory that contains the `agent_crawler` package (your repo root in dev)."""
    return Path(__file__).resolve().parent.parent


def _str(key: str, default: str) -> str:
    v = os.environ.get(key)
    if v is None or str(v).strip() == "":
        return default
    return str(v).strip()


def _int(key: str, default: int) -> int:
    v = os.environ.get(key)
    if v is None or str(v).strip() == "":
        return default
    return int(v)


def _unique_paths(paths: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    for p in paths:
        try:
            r = p.resolve()
        except OSError:
            continue
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def _dotenv_candidate_paths() -> list[Path]:
    """Paths to try in priority order (first existing file wins)."""
    paths: list[Path] = []

    explicit = os.environ.get("AGENT_CRAWLER_ENV_FILE", "").strip()
    if explicit:
        paths.append(Path(explicit).expanduser())

    # Repo root (next to the `agent_crawler` package) — most reliable in development
    paths.append(_project_root() / ".env")

    cwd = Path.cwd()
    paths.append(cwd / ".env")
    for parent in list(cwd.parents)[:10]:
        paths.append(parent / ".env")

    return _unique_paths(paths)


def _load_dotenv_manual(path: Path) -> bool:
    """
    Minimal .env parser (no python-dotenv required).
    Uses utf-8-sig so a UTF-8 BOM does not break the first key.
    """
    if not path.is_file():
        return False
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError:
        return False

    key_re = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, rest = line.partition("=")
        key = key.strip()
        if not key_re.match(key):
            continue
        value = rest.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ[key] = value
    return True


def load_dotenv_files() -> None:
    """
    Load the first `.env` found in search order. Uses `override=True` so values from
    `.env` replace empty placeholders already present in the process environment.
    """
    candidates = _dotenv_candidate_paths()
    load_dotenv = None
    try:
        from dotenv import load_dotenv as _ld
        load_dotenv = _ld
    except ImportError:
        pass

    for path in candidates:
        if not path.is_file():
            continue
        if load_dotenv is not None:
            # override=True: fix Windows/shell empty OPENAI_API_KEY blocking the real key in .env
            load_dotenv(path, override=True)
        else:
            _load_dotenv_manual(path)
        return


load_dotenv_files()

# OpenAI
OPENAI_API_KEY: str | None = os.environ.get("OPENAI_API_KEY") or None
OPENAI_BASE_URL: str | None = _str("OPENAI_BASE_URL", "") or None

# Models (defaults match previous hard-coded values)
AGENT_MODEL: str = _str("AGENT_CRAWLER_AGENT_MODEL", "gpt-4.1-mini")
EMBEDDING_MODEL: str = _str("AGENT_CRAWLER_EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL: str = _str("AGENT_CRAWLER_CHAT_MODEL", "gpt-4.1")

EMBED_DIM: int = _int("AGENT_CRAWLER_EMBED_DIM", 1536)
CHUNK_TOKENS: int = _int("AGENT_CRAWLER_CHUNK_TOKENS", 600)
HTTP_TIMEOUT: float = float(_int("AGENT_CRAWLER_HTTP_TIMEOUT", 15))

DEFAULT_MAX_STEPS: int = _int("AGENT_CRAWLER_MAX_STEPS", 3)
DEFAULT_MAX_URLS_PER_STEP: int = _int("AGENT_CRAWLER_MAX_URLS_PER_STEP", 8)
DEFAULT_RETRIEVAL_K: int = _int("AGENT_CRAWLER_RETRIEVAL_K", 8)


def openai_client() -> "OpenAI":
    """Build an OpenAI client from environment (API key and optional base URL)."""
    from openai import OpenAI

    kwargs: dict = {}
    if OPENAI_BASE_URL:
        kwargs["base_url"] = OPENAI_BASE_URL
    return OpenAI(**kwargs)
