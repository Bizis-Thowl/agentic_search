# agent_crawler

Small **hybrid** pipeline for documentation sites: an LLM **agent** picks which same-origin pages to open next, a **crawler** fetches and cleans HTML, **FAISS + embeddings** retrieve relevant chunks, and a **chat model** answers using only that context (RAG).

## Requirements

- Python 3.9+
- An [OpenAI](https://platform.openai.com/) API key (or compatible endpoint via `OPENAI_BASE_URL`)

## Setup

From the repository root (the folder that contains the `agent_crawler/` package):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copy the example environment file and add your key:

```bash
# Windows (cmd/PowerShell)
copy .env.example .env

# macOS / Linux
# cp .env.example .env
```

Edit `.env` and set at least `OPENAI_API_KEY`. See `.env.example` for model names, crawl limits, and optional `OPENAI_BASE_URL`.

## Command line

Run from the **repository root** so imports and `.env` resolve correctly:

```bash
python -m agent_crawler --url "https://www.th-owl.de/en/skim/documentation/" --question "How do I set up my mail account?"
```

Short flags:

```bash
python -m agent_crawler -q "What is eduroam?" --url "https://example.com/docs/"
```

### Useful options

| Option | Meaning |
|--------|--------|
| `--url` | Starting URL (required) |
| `-q` / `--question` | User question (required) |
| `--steps` | Browsing rounds (default from `AGENT_CRAWLER_MAX_STEPS` in `.env`, usually `3`) |
| `--per-step` | Max URLs to process per round (`AGENT_CRAWLER_MAX_URLS_PER_STEP`) |
| `--k` | Top chunks for retrieval (`AGENT_CRAWLER_RETRIEVAL_K`) |
| `--quiet` | Less progress output |

Example with more crawling and retrieval:

```bash
python -m agent_crawler --url "https://example.com/help/" -q "How do I reset my password?" --steps 4 --k 12
```

If your `.env` lives elsewhere:

```powershell
$env:AGENT_CRAWLER_ENV_FILE = "C:\secrets\agent_crawler.env"
python -m agent_crawler --url "..." -q "..."
```

## Python API

```python
from agent_crawler import hybrid_search

answer = hybrid_search(
    "How do I connect to the VPN?",
    "https://www.example.edu/it/docs/",
    max_steps=3,
    retrieval_k=8,
    verbose=True,
)
print(answer)
```

Optional overrides: `client`, `agent_model`, `embed_model`, `chat_model`, `max_urls_per_step`.

## How it behaves

1. Starts at `--url` and extracts **same-origin** links from each page.
2. The **agent model** chooses up to three unvisited links per page that are most relevant to your question.
3. Text is chunked, embedded, and stored in **FAISS**; the final answer uses the top‑k chunks only.

Static HTML works out of the box. For heavy client-rendered sites, you can replace `fetch_page` in `agent_crawler/crawler.py` with a Playwright-based fetch.

## Troubleshooting

- **`OPENAI_API_KEY is not set`**: Ensure `.env` sits next to the `agent_crawler` package folder, or set `AGENT_CRAWLER_ENV_FILE` to its full path. Install `python-dotenv` or rely on the built-in fallback parser.
- **Empty or irrelevant answers**: Increase `--steps` or `--k`, or point `--url` at a more specific documentation entry page.

Do not commit `.env`; it is listed in `.gitignore`.
