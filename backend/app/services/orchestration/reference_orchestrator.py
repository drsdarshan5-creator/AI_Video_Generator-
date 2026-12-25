import logging
import secrets
import uuid
from pathlib import Path
from typing import Optional

from PIL import Image, UnidentifiedImageError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ...config import settings
from ...models import Character, DialogueLine, Scene
from ...models.db_models import Character as DBCharacter
from ...models.db_models import Scene as DBScene
from ...models.db_models import Story as DBStory
from ..image_providers import ImageGenerationResult
from ..storyboard import StoryboardService
from .provider_router import resolve_provider
from .schemas import (
    ReferenceGenerationRequest,
    ReferenceGenerationResponse,
    VisualCandidate,
)

logger = logging.getLogger(__name__)


class ReferenceOrchestrator:
    """Generate consistent reference candidates through registered image providers."""

    async def generate(
        self,
        request: ReferenceGenerationRequest,
        db: AsyncSession,
    ) -> ReferenceGenerationResponse:
        story = await self._load_story(request.story_id, db)
        if story is None:
            raise ValueError(f"Story '{request.story_id}' was not found.")

        provider_name = request.provider or settings.IMAGE_PROVIDER
        try:
            provider = resolve_provider("image", request.provider)
        except Exception as exc:
            return ReferenceGenerationResponse(
                status="unavailable",
                story_id=request.story_id,
                provider=provider_name,
                ranking_status="unavailable",
                message="Visual references are unavailable with the selected provider.",
                error=str(exc),
            )

        if getattr(provider, "provider_name", "") == "placeholder":
            return ReferenceGenerationResponse(
                status="unavailable",
                story_id=request.story_id,
                provider=provider_name,
                ranking_status="unavailable",
                message="No real image provider is selected. CineAI will not use placeholder images.",
                error="Choose an available image provider in Advanced Settings.",
            )
        if not provider.is_available():
            get_error = getattr(provider, "get_availability_error", None)
            detail = get_error() if callable(get_error) else None
            return ReferenceGenerationResponse(
                status="unavailable",
                story_id=request.story_id,
                provider=provider_name,
                ranking_status="unavailable",
                message="The visual reference provider is unavailable in this environment.",
                error=detail or "The selected image provider is not ready.",
            )

        scenes = sorted(story.scenes or [], key=lambda item: item.scene_number)
        if not scenes:
            return ReferenceGenerationResponse(
                status="failed",
                story_id=request.story_id,
                provider=provider_name,
                ranking_status="unavailable",
                message="CineAI could not find any scenes to visualize.",
                error="The analyzed story contains no scenes.",
            )

        characters = [
            self._character_schema(character)
            for character in (story.characters or [])
        ]
        scene = self._scene_schema(scenes[0])
        storyboard = StoryboardService(image_provider=provider)
        try:
            frame = storyboard.build_frame(scene, characters)
        except Exception as exc:
            logger.exception(
                "Could not normalize a visual reference prompt for story %s",
                request.story_id,
            )
            return ReferenceGenerationResponse(
                status="failed",
                story_id=request.story_id,
                provider=provider_name,
                ranking_status="unavailable",
                message="CineAI could not prepare a visual reference prompt.",
                error=str(exc),
            )

        context = " ".join(
            part.strip()
            for part in (
                story.genre,
                story.logline,
                story.synopsis,
                story.prompt,
            )
            if part and part.strip()
        )
        normalized_prompt = (
            f"Cinematic key art for a {story.genre or 'cinematic drama'} movie. "
            f"Story context: {context}. Scene direction: {frame.visual_prompt}"
        )
        first_seed = (
            request.seed
            if request.seed is not None
            else secrets.randbelow(2**30)
        )
        candidates = []
        failures = []

        for index in range(request.count):
            seed = first_seed + index
            result = await self._generate_candidate(
                provider,
                normalized_prompt,
                {
                    "story_id": request.story_id,
                    "scene_number": scene.scene_number,
                    "seed": seed,
                    "candidate_index": index + 1,
                    "character_names": [item.name for item in characters],
                },
            )
            candidate = self._validated_candidate(result, seed)
            if candidate is None:
                failures.append(result.error or "Image provider returned no valid image.")
                continue
            candidates.append(candidate)

        ranking_status = "disabled"
        recommended_reference_id = None

        status = (
            "generated"
            if len(candidates) == request.count
            else "partial"
            if candidates
            else "failed"
        )
        if status == "generated":
            message = "Visual references are ready to choose."
        elif status == "partial":
            message = "Some references could not be generated. The completed references are safe."
        else:
            message = "CineAI could not generate visual references."

        return ReferenceGenerationResponse(
            status=status,
            story_id=request.story_id,
            normalized_prompt=normalized_prompt,
            provider=provider_name,
            ranking_status=ranking_status,
            recommended_reference_id=recommended_reference_id,
            candidates=candidates,
            message=message,
            error="\n".join(failures) or None,
        )

    @staticmethod
    async def _load_story(story_id: str, db: AsyncSession) -> Optional[DBStory]:
        result = await db.execute(select(DBStory).where(DBStory.id == story_id))
        return result.scalar_one_or_none()

    @staticmethod
    async def _generate_candidate(provider, prompt: str, metadata) -> ImageGenerationResult:
        try:
            result = await provider.generate_image(prompt, metadata)
            if not isinstance(result, ImageGenerationResult):
                result = ImageGenerationResult.model_validate(result)
            return result
        except Exception as exc:
            logger.exception(
                "Image provider %s failed to create reference candidate %s",
                getattr(provider, "provider_name", "unknown"),
                metadata["candidate_index"],
            )
            return ImageGenerationResult(
                provider_name=getattr(provider, "provider_name", "unknown"),
                status="failed",
                prompt_used=prompt,
                metadata=metadata,
                error=f"Image provider failed: {exc}",
            )

    @staticmethod
    def _validated_candidate(
        result: ImageGenerationResult,
        seed: int,
    ) -> Optional[VisualCandidate]:
        if result.status != "generated" or not result.image_path or not result.image_url:
            return None
        path = Path(result.image_path).expanduser().resolve()
        try:
            path.relative_to(settings.MEDIA_ROOT.resolve())
        except ValueError:
            return None
        if not path.is_file() or path.stat().st_size <= 0:
            return None
        try:
            with Image.open(path) as image:
                image.verify()
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
            logger.warning("Generated reference image is unreadable: %s", path)
            return None
        return VisualCandidate(
            reference_id=uuid.uuid4().hex,
            image_url=result.image_url,
            image_path=str(path),
            provider=result.provider_name,
            prompt=result.prompt_used,
            seed=seed,
            metadata=result.metadata,
        )

    @staticmethod
    def _character_schema(character: DBCharacter) -> Character:
        return Character(
            id=character.id,
            story_id=character.story_id,
            name=character.name,
            role=character.role or "Character",
            description=character.description or "",
            personality=character.personality,
            appearance_description=character.description or None,
            visual_prompt=character.visual_prompt,
            voice_name=character.voice_name,
            voice_id=character.voice_id,
        )

    @staticmethod
    def _scene_schema(scene: DBScene) -> Scene:
        return Scene(
            id=scene.id,
            story_id=scene.story_id,
            scene_number=scene.scene_number,
            heading=scene.heading,
            location=scene.location,
            time_of_day=scene.time_of_day,
            mood=scene.mood,
            lighting=scene.lighting,
            weather=getattr(scene, "weather", None),
            shot_type=getattr(scene, "shot_type", "Medium shot"),
            action_description=scene.action_description,
            visual_prompt=scene.visual_prompt,
            camera_movement=scene.camera_movement,
            duration_seconds=scene.duration_seconds,
            dialogues=[
                DialogueLine(
                    character_name=line.get("character_name", ""),
                    text=line.get("text", ""),
                    audio_url=line.get("audio_url"),
                )
                for line in (scene.dialogues or [])
            ],
            image_url=scene.image_url,
            video_url=scene.video_url,
            created_at=scene.created_at,
        )
