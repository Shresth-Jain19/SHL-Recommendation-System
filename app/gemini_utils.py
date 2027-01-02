import os

from dotenv import load_dotenv
from google import genai
from google.genai.types import GenerateContentConfig, Tool, UrlContext

load_dotenv()

MODEL_ID = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

_client = None


def _get_client():
    """Create the client on first use, so text search works without a key."""
    global _client
    if _client is None:
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        _client = genai.Client(api_key=key)
    return _client


def get_query_from_url(url: str) -> str:
    """Summarise a job posting as a search query. Raises if the page cannot be read."""
    prompt = f"""
    Read the job description at this URL:
    {url}

    Write a search query for finding the best SHL assessments for this role.
    Include the job title, key skills, level and any time limit.
    Use at most 2 sentences of plain text.
    If you cannot read the page, reply with exactly: UNREADABLE
    """
    response = _get_client().models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=GenerateContentConfig(tools=[Tool(url_context=UrlContext())]),
    )
    query = (response.text or "").strip()
    if not query or "UNREADABLE" in query:
        raise RuntimeError("Could not read the job posting")
    return query
