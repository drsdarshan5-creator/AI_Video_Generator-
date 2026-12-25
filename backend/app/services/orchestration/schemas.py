from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ReferenceGenerationRequest(BaseModel):
    story_id: str = Field(..., min_length=1)
    count: int = Field(default=3, ge=1, le=3)
    seed: Optional[int] = Field(default=None, ge=0)
    provider: Optional[str] = None
    ranker: Literal["none"] = "none"


class VisualScores(BaseModel):
    story_relevance: int = Field(ge=0, le=100)
    prompt_adherence: int = Field(ge=0, le=100)
    cinematic_composition: int = Field(ge=0, le=100)
    visual_quality: int = Field(ge=0, le=100)
    character_suitability: int = Field(ge=0, le=100)
    continuity_suitability: int = Field(ge=0, le=100)
    overall_score: float = Field(ge=0, le=100)


class VisualCandidate(BaseModel):
    reference_id: str
    image_url: str
    provider: str
    prompt: str
    seed: int
    image_path: str = Field(exclude=True)
    scores: Optional[VisualScores] = None
    visual_description: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ReferenceGenerationResponse(BaseModel):
    status: Literal["generated", "partial", "unavailable", "failed"]
    story_id: str
    normalized_prompt: Optional[str] = None
    provider: Optional[str] = None
    ranking_status: Literal["generated", "unavailable", "failed", "disabled"]
    recommended_reference_id: Optional[str] = None
    candidates: List[VisualCandidate] = Field(default_factory=list)
    message: Optional[str] = None
    error: Optional[str] = None
