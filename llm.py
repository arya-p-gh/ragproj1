import os
from typing import List, Dict

from openai import OpenAI


def get_client() -> OpenAI:
    base_url = os.getenv("OPENAI_API_BASE") or None
    api_key = os.getenv("OPENAI_API_KEY")
    return OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)


def generate_answer(query: str, rag_chunks: List[str], web_results: List[Dict], model: str | None = None) -> str:
    client = get_client()
    model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
    context_sections: List[str] = []
    if rag_chunks:
        context_sections.append("RAG Context:\n" + "\n\n---\n\n".join(rag_chunks))
    if web_results:
        web_texts: List[str] = []
        for r in web_results:
            piece = f"Title: {r.get('title')}\nSnippet: {r.get('snippet')}\nURL: {r.get('link')}"
            web_texts.append(piece)
        context_sections.append("Web Search:\n" + "\n\n---\n\n".join(web_texts))
    combined_context = (
        "\n\n================\n\n".join(context_sections) if context_sections else "No external context available."
    )
    system_prompt = (
        "You are a helpful assistant. Ground all answers strictly in the provided context when possible. "
        "When context is insufficient, state assumptions and proceed cautiously. Cite URLs sparingly by domain."
    )
    user_prompt = (
        f"User Question:\n{query}\n\n"
        f"Context Sources:\n{combined_context}\n\n"
        "Task: Provide a concise, accurate answer grounded in the context. "
        "If multiple sources conflict, note the uncertainty and provide the best-supported answer."
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"LLM error: {e}"
