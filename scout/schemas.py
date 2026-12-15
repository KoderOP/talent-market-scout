"""Pydantic models: request, structured LLM outputs, and the final brief."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class HiringRequest(BaseModel):
    role: str
    location: str
    seniority: Optional[str] = None
    work_mode: Optional[str] = None  # remote / on-site / hybrid
    currency: Optional[str] = None
    details: Optional[str] = None


class ClarifyDecision(BaseModel):
    """LLM verdict on whether the request is specific enough to search."""
    is_clear: bool
    questions: list[str] = Field(default_factory=list)  # capped to 3 in code
    reasoning: str = ""


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(default_factory=list)  # capped in code
    where: str = Field(description="Location string for the jobs API")
    country: str = Field(description="Adzuna country code, e.g. in, us, gb")
    max_days_old: int = 30
    target_postings: int = 100


class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str] = Field(default_factory=list)


class BatchSkills(BaseModel):
    items: list[PostingSkills]


class InsightText(BaseModel):
    fact_id: str = Field(description="id of the computed fact this insight is based on")
    text: str


class Narrative(BaseModel):
    summary: str
    insights: list[InsightText]
    recommended_title: str


# ---- final brief --------------------------------------------------------
Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


class Insight(BaseModel):
    text: str
    confidence: Confidence
    postings_behind: int


class Recommendations(BaseModel):
    job_title: str
    salary_band: Optional[str] = None
    lead_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class RunNotes(BaseModel):
    questions_and_answers: list[dict]
    postings_fetched: int
    postings_analysed: int
    retries_used: int
    assumptions: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
