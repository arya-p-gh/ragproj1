# RAG + Web Search Agent (Streamlit)

A simple Retrieval-Augmented Generation agent that:
- Loads local docs, chunks and embeds them
- Stores embeddings in a FAISS index
- Retrieves top-k chunks for a query
- Performs live web search via Serper.dev
- Combines both contexts and generates an answer using an OpenAI-compatible LLM

## Quick Start

1. Set environment variables:

```bash
export OPENAI_API_KEY=your_openai_key
export SERPER_API_KEY=your_serper_key
# Optional
export OPENAI_API_BASE=https://your-compatible-endpoint/v1
export LLM_MODEL=gpt-4o-mini
export EMBEDDING_MODEL=text-embedding-3-small
```
Alternatively, you can use Streamlit secrets. Create `.streamlit/secrets.toml`:

```toml
OPENAI_API_KEY = "your_openai_key"
SERPER_API_KEY = "your_serper_key"
# Optional
OPENAI_API_BASE = "https://your-compatible-endpoint/v1"
LLM_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"
DOCS_PATH = "data"
TOP_K = "5"
WEB_K = "5"
LLM_TEMPERATURE = "0.2"
```

2. Put your local docs in `data/`.
	- Supports multiple `.txt` and `.md` files; they are concatenated for embedding.
	- You can point to a different folder with `DOCS_PATH`.

3. Install dependencies and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

- `app.py` — Streamlit UI
- `rag.py` — RAG indexer (chunking, embeddings, FAISS, retrieval)
- `web_search.py` — Serper.dev search integration
- `llm.py` — LLM call and prompt assembly
- `data/` — Local document sources (`.txt`/`.md`)

## Notes
- Uses cosine similarity via normalized embeddings and `IndexFlatIP`.
- No training; purely retrieval-based grounding.
- Minimal deps: `streamlit`, `openai`, `faiss-cpu`, `numpy`, `requests`.
