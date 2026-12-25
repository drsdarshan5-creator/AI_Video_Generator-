import logging
from pathlib import Path
from typing import Optional, Sequence, Tuple
from urllib.parse import unquote, urlsplit

from PIL import Image, UnidentifiedImageError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from ...config import settings
from ...models import MovieRenderRequest, MovieRenderResponse, Scene
from ...models.db_models import Scene as DBScene
from ..video import VideoService
from ..video_providers import VideoGenerationRequest, VideoGenerationResult

logger = logging.getLogger(__name__)


class ProductionOrchestrator:
    """Apply production-level validation while delegating to existing services."""

    async def generate_scene_video(
        self,
        request: VideoGenerationRequest,
        scene: Scene,
        stored_scene: Optional[DBScene],
        db: AsyncSession,
        video_service: VideoService,
    ) -> Tuple[VideoGenerationResult, Optional[str]]:
        self._validate_selected_reference(
            request.metadata.get("selected_reference_id"),
            request.metadata.get("selected_reference_url"),
        )
        result = await video_service.generate_scene_video(request)
        if result.status != "generated":
            return result, None

        output_path = result.output_path
        if (
            output_path is None
            or output_path.suffix.lower() != ".mp4"
            or not output_path.is_file()
            or output_path.stat().st_size <= 0
        ):
            return result.model_copy(
                update={
                    "status": "failed",
                    "error": "Video provider reported success without a non-empty MP4 output.",
                }
            ), None

        try:
            relative_path = output_path.resolve().relative_to(
                settings.MEDIA_ROOT.resolve()
            )
        except ValueError:
            return result.model_copy(
                update={
                    "status": "failed",
                    "error": "Generated video is outside the public media directory.",
                }
            ), None

        video_url = f"/generated/{relative_path.as_posix()}"
        if stored_scene is not None:
            stored_scene.video_url = video_url
            try:
                await db.commit()
            except SQLAlchemyError as exc:
                await db.rollback()
                logger.exception(
                    "Could not persist generated video for scene %s",
                    scene.scene_number,
                )
                raise RuntimeError(
                    "Video was generated but its scene reference could not be saved."
                ) from exc
        return result, video_url

    async def start_movie_render(
        self,
        request: MovieRenderRequest,
        scenes: Sequence[Scene],
        video_service: VideoService,
    ) -> MovieRenderResponse:
        """Use the existing movie job pipeline and MovieAssembler unchanged."""
        self._validate_selected_reference(
            request.selected_reference_id,
            request.selected_reference_url,
        )
        return await video_service.start_movie_render(request, scenes=scenes)

    @staticmethod
    def _validate_selected_reference(
        reference_id: Optional[str],
        reference_url: Optional[str],
    ) -> None:
        if reference_id is None and reference_url is None:
            return
        if not reference_id or not reference_url:
            raise ValueError(
                "A selected visual reference requires both its ID and image URL."
            )

        parsed_url = urlsplit(reference_url)
        if (
            parsed_url.scheme
            or parsed_url.netloc
            or parsed_url.query
            or parsed_url.fragment
            or not parsed_url.path.startswith("/generated/images/")
        ):
            raise ValueError("The selected visual reference URL is invalid.")

        relative_path = unquote(parsed_url.path.removeprefix("/generated/"))
        image_path = (settings.MEDIA_ROOT / relative_path).resolve()
        try:
            image_path.relative_to(settings.IMAGE_OUTPUT_DIR.resolve())
        except ValueError as exc:
            raise ValueError(
                "The selected visual reference must be a generated image."
            ) from exc
        if not image_path.is_file() or image_path.stat().st_size <= 0:
            raise ValueError("The selected visual reference image is missing.")
        try:
            with Image.open(image_path) as image:
                image.verify()
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
            raise ValueError(
                "The selected visual reference image is unreadable."
            ) from exc
