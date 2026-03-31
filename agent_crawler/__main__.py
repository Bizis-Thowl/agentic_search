"""CLI: python -m agent_crawler --url ... --question ..."""

from __future__ import annotations

import argparse
import sys

from agent_crawler.config import (
    DEFAULT_MAX_STEPS,
    DEFAULT_MAX_URLS_PER_STEP,
    DEFAULT_RETRIEVAL_K,
    OPENAI_API_KEY,
    openai_client,
)
from agent_crawler.hybrid import hybrid_search


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hybrid browsing agent + RAG: answer questions from a documentation base URL."
    )
    parser.add_argument(
        "--url",
        required=True,
        help='Base URL to crawl (e.g. "https://www.th-owl.de/en/skim/documentation/")',
    )
    parser.add_argument(
        "--question",
        "-q",
        required=True,
        help='User question, e.g. "How do I set up my mail account?"',
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help=f"Maximum browsing rounds (default: {DEFAULT_MAX_STEPS} from env or config)",
    )
    parser.add_argument(
        "--per-step",
        type=int,
        default=DEFAULT_MAX_URLS_PER_STEP,
        help=f"Max URLs to process per step (default: {DEFAULT_MAX_URLS_PER_STEP})",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_RETRIEVAL_K,
        help=f"Top-k chunks for retrieval (default: {DEFAULT_RETRIEVAL_K})",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Less console output",
    )
    args = parser.parse_args()

    if not (OPENAI_API_KEY and OPENAI_API_KEY.strip()):
        print(
            "Error: OPENAI_API_KEY is not set after loading .env.\n"
            "  • Put OPENAI_API_KEY=... in a repo-root `.env` (same folder as `agent_crawler/` package).\n"
            "  • Or set `AGENT_CRAWLER_ENV_FILE` to the full path of your `.env`.\n"
            "  • Ensure `python-dotenv` is installed (`pip install python-dotenv`) or a fallback parser will run.\n"
            "  • If `OPENAI_API_KEY` is already set in the shell to an empty value, it is still overridden from `.env` when loading succeeds.",
            file=sys.stderr,
        )
        sys.exit(1)

    client = openai_client()
    result = hybrid_search(
        args.question,
        args.url,
        client,
        max_steps=args.steps,
        max_urls_per_step=args.per_step,
        retrieval_k=args.k,
        verbose=not args.quiet,
    )
    print("\n" + "=" * 60)
    print("FINAL ANSWER")
    print("=" * 60 + "\n")
    print(result)


if __name__ == "__main__":
    main()
