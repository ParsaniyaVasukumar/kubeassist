from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=6000)   # long enough for a pasted manifest
    history: list[Message] = Field(default_factory=list, max_length=10)
    k: int = Field(default=5, ge=1, le=10)
    include_trace: bool = False


class Source(BaseModel):
    source: str
    title: str = ""
    section: str = ""
    score: float
    snippet: str = ""


class AskResponse(BaseModel):
    request_id: str
    answer: str
    sources: list[Source]
    intent: str | None = None
    blocked: bool = False
    guardrails: dict
    cached: bool = False
    timings_ms: dict
    usage: dict
    trace: list[str] | None = None
