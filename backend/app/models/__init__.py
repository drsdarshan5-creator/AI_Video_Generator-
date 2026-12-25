from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field, field_validator
from datetime import datetime


# ============================================================================
# Project Schemas
# ============================================================================

class ProjectCreate(BaseModel):
    """Schema for creating a new creative film project."""
    name: str = Field(..., min_length=1, max_length=255, description="Project name")
    description: Optional[str] = Field(default=None, description="Optional project description or notes")


class ProjectResponse(BaseModel):
    """Schema for project details."""
    id: str
    name: str
    description: Optional[str] = None
    created_at: datetime
    updated_at: Optional[datetime] = None


# ============================================================================
# Character Schemas
# ============================================================================

class Character(BaseModel):
    """Model representing an analyzed story character."""
    id: str = Field(..., description="Unique character identifier")
    story_id: Optional[str] = Field(default=None, description="Associated story ID")
    name: str = Field(..., min_length=1, description="Character name")
    role: Optional[str] = Field(default="Protagonist", description="Narrative role (Protagonist, Mentor, Antagonist, Supporting)")
    description: str = Field(..., description="Physical and narrative character background")
    personality: Optional[str] = Field(default=None, description="Behavioral traits, temperament, and mannerisms")
    appearance_description: Optional[str] = Field(default=None, description="Reusable physical appearance description")
    age_range: Optional[str] = Field(default=None, description="Optional broad age range")
    clothing_style: Optional[str] = Field(default=None, description="Reusable clothing and style description")
    visual_prompt: str = Field(..., min_length=1, description="AI image generation prompt ensuring visual consistency")
    voice_name: Optional[str] = Field(default="Default Narrator", description="Voice profile/name")
    voice_id: Optional[str] = Field(default=None, description="TTS voice identifier")
    created_at: Optional[datetime] = Field(default=None, description="Timestamp created")

    @field_validator("name", "visual_prompt")
    @classmethod
    def validate_character_text(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Character name and visual metadata are required.")
        return value.strip()


# ============================================================================
# Scene & Dialogue Schemas
# ============================================================================

class DialogueLine(BaseModel):
    """Model representing a spoken dialogue line within a scene."""
    character_name: str = Field(..., min_length=1, description="Name of speaking character")
    text: str = Field(..., min_length=1, description="Spoken dialogue text")
    audio_url: Optional[str] = Field(default=None, description="Generated TTS dialogue audio file URL")

    @field_validator("character_name", "text")
    @classmethod
    def validate_dialogue_text(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Dialogue character name and text are required.")
        return value.strip()


class Scene(BaseModel):
    """Model representing a screenplay scene and storyboard visual frame."""
    id: Optional[int] = Field(default=None, description="Database scene ID")
    story_id: Optional[str] = Field(default=None, description="Associated story ID")
    scene_number: int = Field(..., ge=1, description="Sequential scene index")
    heading: str = Field(..., min_length=1, description="Slugline / Scene heading (e.g. INT. COFFEE SHOP - DAY)")
    location: Optional[str] = Field(default=None, description="Scene location environment")
    time_of_day: Optional[str] = Field(default=None, description="Time of day (DAY, NIGHT, DAWN, DUSK, CONTINUOUS)")
    mood: Optional[str] = Field(default=None, description="Emotional or dramatic mood")
    lighting: Optional[str] = Field(default=None, description="Visual lighting aesthetic")
    weather: Optional[str] = Field(default=None, description="Weather or environmental conditions")
    shot_type: Optional[str] = Field(default="Medium shot", description="Primary shot composition")
    action_description: str = Field(..., description="Action, blocking, and atmosphere description")
    visual_prompt: str = Field(..., description="Diffusion image prompt for the scene storyboard")
    camera_movement: Optional[str] = Field(default="Static shot", description="Camera angle or motion description")
    duration_seconds: int = Field(default=5, ge=1, le=60, description="Estimated scene duration in seconds")
    dialogues: List[DialogueLine] = Field(default_factory=list, description="Scene dialogue lines")
    image_url: Optional[str] = Field(default=None, description="Rendered visual storyboard image URL")
    video_url: Optional[str] = Field(default=None, description="Rendered scene video clip URL")
    created_at: Optional[datetime] = Field(default=None, description="Timestamp created")

    @field_validator("heading", "action_description", "visual_prompt")
    @classmethod
    def validate_scene_text(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Scene heading, action, and visual metadata are required.")
        return value.strip()


class ScreenplayScene(BaseModel):
    """Structured screenplay representation of a film scene."""
    scene_number: int = Field(..., ge=1)
    heading: str = Field(..., min_length=1)
    location: Optional[str] = None
    time_of_day: Optional[str] = None
    mood: Optional[str] = None
    lighting: Optional[str] = None
    weather: Optional[str] = None
    shot_type: Optional[str] = None
    action_description: str = Field(..., min_length=1)
    visual_prompt: Optional[str] = None
    camera_movement: Optional[str] = None
    duration_seconds: int = Field(default=5, ge=1, le=60)
    dialogues: List[DialogueLine] = Field(default_factory=list)
    transition: Optional[str] = None


class ScreenplayDocument(BaseModel):
    """Structured screenplay output independent of a generation runtime."""
    title: str
    genre: str
    logline: str
    theme: Optional[str] = None
    tone: Optional[str] = None
    provider: Optional[str] = None
    characters: List[Character] = Field(default_factory=list)
    scenes: List[ScreenplayScene] = Field(default_factory=list)
    formatted_text: str


class StoryboardCharacterReference(BaseModel):
    character_id: str
    name: str
    visual_description: str


class StoryboardFrame(BaseModel):
    """Structured visual frame specification for one screenplay scene."""
    scene_number: int = Field(..., ge=1)
    scene_heading: str = Field(..., min_length=1)
    location: Optional[str] = None
    time_of_day: Optional[str] = None
    mood: Optional[str] = None
    lighting: Optional[str] = None
    weather: Optional[str] = None
    shot_type: Optional[str] = None
    camera_movement: Optional[str] = None
    duration_seconds: int = Field(..., ge=1, le=60)
    action_description: str = Field(..., min_length=1)
    character_references: List[StoryboardCharacterReference] = Field(default_factory=list)
    recurring_character_references: List[StoryboardCharacterReference] = Field(default_factory=list)
    previous_scene_reference: Optional[int] = None
    continuity_notes: List[str] = Field(default_factory=list)
    visual_prompt: str = Field(..., min_length=1)
    dialogue_summary: List[DialogueLine] = Field(default_factory=list)
    image_url: Optional[str] = None
    status: Literal["pending", "generated", "placeholder", "failed"] = "pending"
    image_path: Optional[str] = None
    provider_name: Optional[str] = None
    generation_metadata: Dict[str, Any] = Field(default_factory=dict)
    generation_error: Optional[str] = None


# ============================================================================
# Story Analysis Schemas
# ============================================================================

class StoryAnalysisRequest(BaseModel):
    """Request payload for story analysis."""
    prompt: str = Field(..., min_length=10, description="Raw story idea or narrative premise")
    genre: Optional[str] = Field(default="Cinematic Drama", description="Genre style and visual motif")
    target_duration_minutes: Optional[int] = Field(default=1, ge=1, le=120, description="Target movie duration in minutes")
    provider: Optional[str] = Field(default=None, description="Story analyzer provider ('rule_based' or 'local_llm'); defaults to STORY_ANALYZER_PROVIDER")
    project_id: Optional[str] = Field(default=None, description="Optional parent project identifier")


class StoryAnalysisResponse(BaseModel):
    """Response payload containing comprehensive analyzed story breakdown."""
    story_id: str = Field(..., description="Unique story identifier")
    project_id: Optional[str] = Field(default=None, description="Associated project ID")
    title: str = Field(..., description="Catchy dramatic title")
    logline: str = Field(..., description="Single-sentence narrative hook and conflict")
    synopsis: Optional[str] = Field(default=None, description="Structured three-act story synopsis")
    theme: Optional[str] = Field(default=None, description="Core philosophical or emotional theme")
    tone: Optional[str] = Field(default=None, description="Cinematic visual and dramatic tone")
    genre: str = Field(..., description="Story genre")
    status: Optional[str] = Field(default="analyzed", description="Workflow lifecycle status")
    provider: Optional[str] = Field(default="rule_based", description="Provider used for analysis")
    characters: List[Character] = Field(default_factory=list, description="Extracted characters")
    scenes: List[Scene] = Field(default_factory=list, description="Screenplay scene breakdown")
    created_at: datetime = Field(default_factory=datetime.utcnow, description="Creation timestamp")
    updated_at: Optional[datetime] = Field(default=None, description="Last update timestamp")


class StoryListResponse(BaseModel):
    """Response payload listing stories."""
    stories: List[StoryAnalysisResponse]
    total: int


# ============================================================================
# Storyboard & Media Schemas
# ============================================================================

class StoryboardGenerateRequest(BaseModel):
    """Request payload to generate visual storyboard for a scene."""
    scene_number: int = Field(..., ge=1, description="Scene number to visualize")
    story_id: Optional[str] = Field(default=None, description="Optional story ID to disambiguate scenes")
    prompt_override: Optional[str] = Field(default=None, description="Optional custom prompt override")
    provider: Optional[str] = Field(default=None, description="Optional registered image provider override")


class VoiceGenerateRequest(BaseModel):
    """Request payload to synthesize dialogue audio."""
    character_name: str = Field(..., description="Name of character speaking")
    dialogue_text: str = Field(..., description="Dialogue text to synthesize")
    voice_id: Optional[str] = Field(default=None, description="Voice profile identifier")


class MovieRenderRequest(BaseModel):
    """Request payload to assemble the final movie."""
    story_id: str = Field(..., description="Story identifier to compile")
    title: str = Field(..., description="Movie title")
    fps: int = Field(default=24, description="Frames per second")
    resolution: str = Field(default="1080p", description="Output resolution")
    narration_text: Optional[str] = Field(default=None, max_length=20000)
    selected_reference_id: Optional[str] = Field(default=None, max_length=128)
    selected_reference_url: Optional[str] = Field(default=None, max_length=500)


class MovieRenderResponse(BaseModel):
    """Response payload tracking movie rendering progress."""
    movie_id: str
    story_id: str
    title: str
    status: str = Field(default="processing", description="Job status: processing, completed, failed")
    progress: int = Field(default=0, ge=0, le=100)
    video_url: Optional[str] = None
    message: Optional[str] = None
    selected_reference_id: Optional[str] = None
    selected_reference_url: Optional[str] = None
    voice_status: Optional[str] = None
    audio_status: Optional[str] = None
    duration_seconds: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[int] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
