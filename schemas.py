"""
Pydantic schemas for request/response validation.
This is part of the "Request validation and guardrails" engineering improvement:
- question length limits (prevents abuse / runaway token costs)
- strips/normalizes whitespace
- rejects empty or whitespace-only input
- optional session_id for conversation memory
"""
from pydantic import BaseModel, Field, field_validator
from typing import Optional, Literal, Any


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    session_id: Optional[str] = Field(
        default="default",
        description="Optional session id to maintain conversation memory across calls.",
        max_length=100,
    )

    @field_validator("question")
    @classmethod
    def question_must_have_content(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("question cannot be empty or whitespace only")
        return cleaned


class AskResponse(BaseModel):
    answer: str
    intent: Literal["rag_query", "create_ticket", "employee_lookup", "general", "fallback"]
    action_taken: Optional[dict[str, Any]] = None
    sources: Optional[list[str]] = None
    session_id: str
