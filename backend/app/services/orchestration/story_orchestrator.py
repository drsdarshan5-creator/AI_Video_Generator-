from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession

from ...models import StoryAnalysisRequest, StoryAnalysisResponse
from ..story_analyzer import StoryAnalyzerService


class StoryOrchestrator:
    """Coordinate story analysis through the existing story service."""

    def __init__(self, service: Optional[StoryAnalyzerService] = None) -> None:
        self.service = service or StoryAnalyzerService()

    async def analyze(
        self,
        request: StoryAnalysisRequest,
        db: AsyncSession,
    ) -> StoryAnalysisResponse:
        return await self.service.analyze(request, db=db)
