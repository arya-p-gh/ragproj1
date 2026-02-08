import os
from typing import List, Dict

import requests


def web_search(query: str, num_results: int = 5) -> List[Dict]:
    """Perform web search via Serper.dev and return a list of results.

    Each result contains title, snippet, link.
    """
    api_key = os.getenv("SERPER_API_KEY")
    if not api_key:
        return []
    headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}
    payload = {"q": query, "num": num_results}
    try:
        r = requests.post(
            "https://google.serper.dev/search", headers=headers, json=payload, timeout=20
        )
        r.raise_for_status()
        data = r.json()
        results = []
        for item in data.get("organic", [])[: num_results]:
            results.append(
                {
                    "title": item.get("title"),
                    "snippet": item.get("snippet"),
                    "link": item.get("link"),
                }
            )
        return results
    except Exception:
        return []
