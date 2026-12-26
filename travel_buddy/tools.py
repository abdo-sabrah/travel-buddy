"""
CONCEPT: Tools
--------------
Three tools bound to the LLM:

1. search_web         - searches the web with Tavily, a search API made for
                         AI agents (needs a free TAVILY_API_KEY). If a search
                         can't run, the result starts with SEARCH_FAILED so
                         the UI can warn the user (see util.py).
2. scrape_page         - fetches a real URL (e.g. one returned by search_web)
                         and pulls out readable text. This is the literal
                         "web scraping" piece.
3. propose_preference  - a *deliberately inert* tool. The LLM calls it when
                         it detects the user stating a travel like/dislike, but
                         its Python body never actually runs — the graph
                         intercepts this specific tool call and routes to a
                         human-in-the-loop review node instead (see graph.py).
                         This is a common real pattern: give the model a
                         tool whose *call* is the signal, and let a graph
                         node decide what to do with it.
"""
import os

import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool

from .util import SEARCH_FAILED

HEADERS = {"User-Agent": "Mozilla/5.0 (LangGraph learning project)"}


@tool
def search_web(query: str) -> str:
    """Search the web for travel guides, destinations, attractions, or
    transport and cost info. Returns a short list of titles, snippets and URLs.
    Use this before scrape_page when you don't have a URL yet."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return f"{SEARCH_FAILED} TAVILY_API_KEY is not set in .env."

    try:
        resp = requests.post(
            "https://api.tavily.com/search",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"query": query, "max_results": 5},
            timeout=20,
        )
        resp.raise_for_status()
        results = resp.json()["results"]
    except (requests.RequestException, KeyError) as e:
        return f"{SEARCH_FAILED} {e}"

    if not results:
        return f"No results found for '{query}'."
    return "\n\n".join(
        f"- {r['title']}\n  {r['content'][:500]}\n  {r['url']}" for r in results
    )


@tool
def scrape_page(url: str) -> str:
    """Fetch a web page by URL and extract its main readable text (headings
    and paragraphs). Use this to read a travel guide or article that
    search_web surfaced, e.g. to pull out sights, routes or prices."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
    except requests.RequestException as e:
        return f"Could not fetch {url}: {e}"

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    chunks = [
        el.get_text(" ", strip=True)
        for el in soup.find_all(["h1", "h2", "h3", "li", "p"])
    ]
    text = "\n".join(c for c in chunks if len(c) > 20)
    return text[:3000] if text else "No readable content found on that page."


@tool
def propose_preference(preference: str, sentiment: str) -> str:
    """Call this when the user clearly states they LIKE or DISLIKE
    something about travelling, so it can be remembered for next time.
    preference is a short phrase, e.g. 'museums', 'beaches', 'long hikes'.
    sentiment must be exactly 'likes' or 'dislikes'.
    IMPORTANT: this requires human approval before anything is saved —
    do not call any other tool in the same turn as this one."""
    # Never actually executed: graph.py routes this call to a
    # human-in-the-loop node instead of the normal tool executor.
    return "pending human review"


SEARCH_TOOLS = [search_web, scrape_page]
ALL_TOOLS = [search_web, scrape_page, propose_preference]
