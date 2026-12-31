"""HTTP API, and the web page when it has been built."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from .catalog import Assessment, load_catalog
from .job_posts import JobPageError, gemini_model, is_url, read_job_page, summarize
from .search import SearchEngine, find_time_limit

WEB_DIR = Path(__file__).resolve().parents[2] / "web" / "dist"
LONG_TEXT = 700  # characters; longer text is treated as a full job description


class RecommendRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20_000)] = Field(
        description="What you are hiring for, a full job description, or the URL of a public job posting."
    )
    top_k: int = Field(5, ge=1, le=10)
    max_minutes: int | None = Field(None, ge=1, le=600, description="Leave out longer assessments.")
    detect_time_limit: bool = Field(
        True, description='Read limits such as "in 40 minutes" from short queries.'
    )
    individual_only: bool = Field(False, description="Leave out pre-packaged job solutions.")


class AssessmentOut(BaseModel):
    name: str
    url: str = Field(description="Address in SHL's 2025 catalog. SHL has since removed these pages.")
    related_page: str = Field(description="Closest page on SHL's current site.")
    description: str
    duration: str
    max_minutes: int | None
    test_types: list[str]
    job_levels: list[str]
    languages: list[str]
    remote_testing: bool
    adaptive: bool
    pre_packaged: bool


class RecommendResponse(BaseModel):
    source: Literal["text", "job_page"]
    summary: str | None = Field(
        description="The search Gemini wrote from a long description, if it was used."
    )
    max_minutes: int | None = Field(description="The time limit that was applied.")
    results: list[AssessmentOut]


def to_output(item: Assessment) -> AssessmentOut:
    return AssessmentOut.model_validate(item, from_attributes=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = SearchEngine(load_catalog())
    yield


app = FastAPI(title="SHL Assessment Recommender", version="2.0.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict:
    return {
        "status": "healthy",
        "assessments": len(request.app.state.engine.catalog),
        "gemini_model": gemini_model(),
        "commit": os.environ.get("RENDER_GIT_COMMIT", "")[:7] or None,  # set by Render
    }


@app.post("/recommend")
def recommend(body: RecommendRequest, request: Request) -> RecommendResponse:
    from_page = is_url(body.query)
    try:
        text = read_job_page(body.query) if from_page else body.query
    except JobPageError as error:
        raise HTTPException(422, str(error)) from None
    is_long = len(text) > LONG_TEXT
    # Long descriptions mention other times ("reply within 5 minutes"), so only short
    # queries are read for a limit.
    limit = body.max_minutes
    if limit is None and body.detect_time_limit and not from_page and not is_long:
        limit = find_time_limit(text)
    summary = summarize(text) if is_long else None
    results = request.app.state.engine.search(summary or text, body.top_k, limit, body.individual_only)
    return RecommendResponse(
        source="job_page" if from_page else "text",
        summary=summary,
        max_minutes=limit,
        results=[to_output(item) for item in results],
    )


if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
