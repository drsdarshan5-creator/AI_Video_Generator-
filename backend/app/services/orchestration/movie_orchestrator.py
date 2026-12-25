from typing import Optional, Sequence, Tuple

from sqlalchemy.ext.asyncio import AsyncSession

from ...models import (
    MovieRenderRequest,
    MovieRenderResponse,
    Scene,
    StoryAnalysisRequest,
    StoryAnalysisResponse,
)
from ...models.db_models import Scene as DBScene
from ..video import VideoService
from ..video_providers import VideoGenerationRequest, VideoGenerationResult
from .production_orchestrator import ProductionOrchestrator
from .reference_orchestrator import ReferenceOrchestrator
from .schemas import ReferenceGenerationRequest, ReferenceGenerationResponse
from .story_orchestrator import StoryOrchestrator


class MovieOrchestrator:
    """Compose existing narrative, provider, and production services."""

    def __init__(
        self,
        story: Optional[StoryOrchestrator] = None,
        references: Optional[ReferenceOrchestrator] = None,
        production: Optional[ProductionOrchestrator] = None,
    ) -> None:
        self.story = story or StoryOrchestrator()
        self.references = references or ReferenceOrchestrator()
        self.production = production or ProductionOrchestrator()

    async def analyze_story(
        self,
        request: StoryAnalysisRequest,
        db: AsyncSession,
    ) -> StoryAnalysisResponse:
        return await self.story.analyze(request, db)

    async def generate_references(
        self,
        request: ReferenceGenerationRequest,
        db: AsyncSession,
    ) -> ReferenceGenerationResponse:
        return await self.references.generate(request, db)

    async def generate_scene_video(
        self,
        request: VideoGenerationRequest,
        scene: Scene,
        stored_scene: Optional[DBScene],
        db: AsyncSession,
        video_service: VideoService,
    ) -> Tuple[VideoGenerationResult, Optional[str]]:
        return await self.production.generate_scene_video(
            request,
            scene,
            stored_scene,
            db,
            video_service,
        )

    async def start_movie_render(
        self,
        request: MovieRenderRequest,
        scenes: Sequence[Scene],
        video_service: VideoService,
    ) -> MovieRenderResponse:
        return await self.production.start_movie_render(
            request,
            scenes,
            video_service,
        )


movie_orchestrator = MovieOrchestrator()
