import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from ..database import get_db
from ..services.orchestration.movie_orchestrator import movie_orchestrator
from ..services.orchestration.schemas import (
    ReferenceGenerationRequest,
    ReferenceGenerationResponse,
)

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/generate", response_model=ReferenceGenerationResponse)
async def generate_visual_references(
    request: ReferenceGenerationRequest,
    db: AsyncSession = Depends(get_db),
):
    """Generate real visual candidates and rank them when an evaluator is ready."""
    try:
        return await movie_orchestrator.generate_references(request, db)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(
            "Visual reference orchestration failed for story %s",
            request.story_id,
        )
        raise HTTPException(
            status_code=500,
            detail="Visual reference generation failed.",
        ) from exc
