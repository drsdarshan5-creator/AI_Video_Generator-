import uuid
import asyncio
import logging
import wave
from pathlib import Path
from typing import Dict, Any, List, Optional, Sequence
from sqlalchemy.exc import SQLAlchemyError
from ..config import settings
from ..database import AsyncSessionLocal
from ..models import DialogueLine, MovieRenderRequest, MovieRenderResponse, Scene
from ..models.db_models import Movie as DBMovie
from ..models.db_models import Scene as DBScene
from .audio import AudioService
from .audio_providers import AudioGenerationResult
from .movie_assembler import (
    MovieAssembler,
    MovieAssemblyError,
    MovieAssemblyRequest,
    MovieAudioAsset,
    MovieSceneAssets,
)
from .video_providers import (
    BaseVideoProvider,
    VideoGenerationRequest,
    VideoGenerationResult,
    get_video_provider,
)
from .voice import VoiceService

logger = logging.getLogger("uvicorn")


class VideoService:
    """Service to generate video clips and stitch them into a complete movie."""

    def __init__(
        self,
        video_provider: Optional[BaseVideoProvider] = None,
        audio_service: Optional[AudioService] = None,
        movie_assembler: Optional[MovieAssembler] = None,
        voice_service: Optional[VoiceService] = None,
    ):
        self.videos_dir = settings.VIDEOS_DIR
        self.movies_dir = settings.MOVIES_DIR
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._movie_audio_results: Dict[str, List[Dict[str, Any]]] = {}
        self._render_tasks: Dict[str, asyncio.Task] = {}
        self._persisted_movie_ids: set[str] = set()
        self.video_provider = (
            video_provider if video_provider is not None else get_video_provider()
        )
        provider_status = (
            "placeholder"
            if self.video_provider.name == "placeholder"
            else "available"
            if self.video_provider.is_available()
            else "unavailable"
        )
        logger.info(
            "Selected video provider=%s provider_status=%s",
            self.video_provider.name,
            provider_status,
        )
        self.audio_service = (
            audio_service if audio_service is not None else AudioService()
        )
        self.voice_service = (
            voice_service if voice_service is not None else VoiceService()
        )
        self.movie_assembler = (
            movie_assembler
            if movie_assembler is not None
            else MovieAssembler()
        )

    async def generate_scene_video(
        self,
        request: VideoGenerationRequest,
    ) -> VideoGenerationResult:
        """Delegate one scene-video request to the configured provider."""
        provider_name = request.provider or self.video_provider.name
        try:
            selected_provider = (
                get_video_provider(request.provider)
                if request.provider
                else self.video_provider
            )
            provider_name = selected_provider.name
            logger.info(
                "[VIDEO SERVICE] selected_provider=%s provider_class=%s "
                "provider_module=%s scene_id=%s prompt=%r",
                provider_name,
                selected_provider.__class__.__qualname__,
                selected_provider.__class__.__module__,
                request.scene_id,
                request.prompt,
            )
            provider_available = selected_provider.is_available()
            provider_status = (
                "placeholder"
                if provider_name == "placeholder"
                else "available"
                if provider_available
                else "unavailable"
            )
            logger.info(
                "[VIDEO SERVICE] selected_provider=%s provider_status=%s scene_id=%s",
                provider_name,
                provider_status,
                request.scene_id,
            )
            if provider_name == "placeholder":
                result = VideoGenerationResult(
                    provider=provider_name,
                    status="failed",
                    metadata=request.metadata.copy(),
                    error=(
                        "The configured video provider is 'placeholder' and cannot "
                        "generate real scene videos. Select CogVideoX."
                    ),
                )
            elif not provider_available:
                result = VideoGenerationResult(
                    provider=provider_name,
                    status="failed",
                    metadata=request.metadata.copy(),
                    error=selected_provider.get_availability_error()
                    or f"Video provider '{provider_name}' is unavailable.",
                )
            else:
                logger.info(
                    "[VIDEO SERVICE] calling provider.generate_video "
                    "provider=%s scene_id=%s",
                    provider_name,
                    request.scene_id,
                )
                result = await selected_provider.generate_video(request)
                if not isinstance(result, VideoGenerationResult):
                    result = VideoGenerationResult.model_validate(result)
                if result.status == "placeholder":
                    result = result.model_copy(
                        update={
                            "status": "failed",
                            "error": result.error
                            or (
                                f"Video provider '{provider_name}' returned a "
                                "placeholder instead of a generated MP4."
                            ),
                        }
                    )
            result.metadata.setdefault("processed_video_prompt", request.prompt)
            output_path = result.output_path
            output_exists = output_path is not None and output_path.is_file()
            output_size = output_path.stat().st_size if output_exists else None
            logger.info(
                "[OUTPUT] provider=%s scene_id=%s status=%s path=%s "
                "exists=%s size_bytes=%s duration_seconds=%s resolution=%sx%s fps=%s",
                result.provider,
                request.scene_id,
                result.status,
                output_path,
                output_exists,
                output_size,
                result.duration_seconds,
                result.width,
                result.height,
                result.fps,
            )
            return result
        except Exception as exc:
            logger.exception(
                "[VIDEO SERVICE] provider selection/generation failed "
                "provider=%s scene_id=%s",
                provider_name,
                request.scene_id,
            )
            return VideoGenerationResult(
                provider=provider_name,
                status="failed",
                metadata=request.metadata.copy(),
                error=f"Video provider '{provider_name}' failed: {exc}",
            )

    async def start_movie_render(
        self,
        request: MovieRenderRequest,
        scenes: Optional[Sequence[Scene]] = None,
    ) -> MovieRenderResponse:
        """Initiate asynchronous rendering job for full movie."""
        movie_id = f"mov_{uuid.uuid4().hex[:8]}"
        movie_scenes = list(scenes or [])

        job_info = {
            "movie_id": movie_id,
            "story_id": request.story_id,
            "title": request.title,
            "status": "processing",
            "progress": 0,
            "video_url": None,
            "message": "Queued for scene asset validation.",
            "selected_reference_id": request.selected_reference_id,
            "selected_reference_url": request.selected_reference_url,
            "voice_status": (
                "pending"
                if request.narration_text
                or any(scene.dialogues for scene in movie_scenes)
                else "not_required"
            ),
            "audio_status": (
                "pending"
                if movie_scenes and self.audio_service.provider.name != "placeholder"
                else "unavailable"
                if movie_scenes
                else "not_required"
            ),
            "duration_seconds": sum(
                scene.duration_seconds for scene in movie_scenes
            ),
            "fps": request.fps,
        }
        await self._create_persisted_movie(job_info)
        self._jobs[movie_id] = job_info
        self._movie_audio_results[movie_id] = []

        task = asyncio.create_task(
            self._process_render(
                movie_id,
                request.title,
                movie_scenes,
                story_id=request.story_id,
                fps=request.fps,
                resolution=request.resolution,
                narration_text=request.narration_text,
                selected_reference_id=request.selected_reference_id,
                selected_reference_url=request.selected_reference_url,
            )
        )
        self._render_tasks[movie_id] = task
        task.add_done_callback(
            lambda _task, current_id=movie_id: self._render_tasks.pop(
                current_id,
                None,
            )
        )

        return MovieRenderResponse(**job_info)

    async def get_job_status(self, movie_id: str) -> MovieRenderResponse:
        """Get status of an existing movie rendering job."""
        job = self._jobs.get(movie_id)
        if job is not None:
            return MovieRenderResponse(**job)

        try:
            async with AsyncSessionLocal() as db:
                movie = await db.get(DBMovie, movie_id)
                if movie is not None and movie.status == "processing":
                    movie.status = "failed"
                    movie.progress = 100
                    movie.video_url = None
                    movie.message = (
                        "Movie rendering was interrupted by a backend restart."
                    )
                    await db.commit()
        except SQLAlchemyError as exc:
            logger.exception("Could not retrieve movie job %s", movie_id)
            raise RuntimeError("Movie render status is temporarily unavailable.") from exc

        if movie is None:
            return MovieRenderResponse(
                movie_id=movie_id,
                story_id="",
                title="",
                status="failed",
                progress=0,
                message="Movie render job not found",
            )

        return MovieRenderResponse(
            movie_id=movie.id,
            story_id=movie.story_id or "",
            title=movie.title,
            status=movie.status,
            progress=movie.progress,
            video_url=movie.video_url,
            message=movie.message,
            created_at=movie.created_at,
        )

    def get_movie_audio_results(
        self,
        movie_id: str,
    ) -> Optional[List[Dict[str, Any]]]:
        """Return generated scene-audio metadata for an existing movie job."""
        if movie_id not in self._jobs:
            return None
        return list(self._movie_audio_results.get(movie_id, []))

    async def _create_persisted_movie(self, job: Dict[str, Any]) -> None:
        try:
            async with AsyncSessionLocal() as db:
                db.add(
                    DBMovie(
                        id=job["movie_id"],
                        story_id=job["story_id"],
                        title=job["title"],
                        status=job["status"],
                        progress=job["progress"],
                        video_url=job["video_url"],
                        message=job["message"],
                    )
                )
                await db.commit()
        except SQLAlchemyError:
            logger.exception(
                "Could not persist movie job %s",
                job["movie_id"],
            )
            raise
        self._persisted_movie_ids.add(job["movie_id"])

    async def _update_job(self, movie_id: str, **updates: Any) -> None:
        job = self._jobs.get(movie_id)
        if movie_id not in self._persisted_movie_ids:
            if job is not None:
                job.update(updates)
            return

        try:
            async with AsyncSessionLocal() as db:
                movie = await db.get(DBMovie, movie_id)
                if movie is None:
                    self._persisted_movie_ids.discard(movie_id)
                else:
                    for field in ("status", "progress", "video_url", "message"):
                        if field in updates:
                            setattr(movie, field, updates[field])
                    await db.commit()
        except SQLAlchemyError:
            logger.exception("Could not persist movie job status for %s", movie_id)
            if job is not None:
                job.update(updates)
                job["message"] = (
                    f"{job.get('message', '')} "
                    "Movie status could not be saved to PostgreSQL."
                ).strip()
            return

        if job is not None:
            job.update(updates)

    async def _process_render(
        self,
        movie_id: str,
        title: str,
        scenes: Optional[Sequence[Scene]] = None,
        *,
        story_id: Optional[str] = None,
        fps: int = 24,
        resolution: str = "1080p",
        narration_text: Optional[str] = None,
        selected_reference_id: Optional[str] = None,
        selected_reference_url: Optional[str] = None,
    ):
        """Assemble local scene assets into the final movie."""
        movie_scenes = list(scenes or [])
        logger.info(
            "[PRODUCTION] movie_id=%s selected_reference_id=%s "
            "selected_reference_url=%s scene_count=%s",
            movie_id,
            selected_reference_id,
            selected_reference_url,
            len(movie_scenes),
        )
        audio_enabled = (
            bool(movie_scenes)
            and self.audio_service.provider.name != "placeholder"
        )
        try:
            preflight_request = self._build_assembly_request(
                movie_id=movie_id,
                story_id=story_id or (
                    movie_scenes[0].story_id if movie_scenes else None
                ),
                title=title,
                scenes=movie_scenes,
                fps=fps,
                resolution=resolution,
            )
            await asyncio.to_thread(
                self.movie_assembler.validate_assets,
                preflight_request,
            )
        except Exception as exc:
            logger.exception("Movie asset validation failed for movie %s", movie_id)
            await self._update_job(
                movie_id,
                status="failed",
                progress=100,
                video_url=None,
                message=f"Movie asset validation failed: {exc}",
            )
            return

        await self._update_job(
            movie_id,
            progress=15,
            message="Scene assets validated; preparing the ordered timeline.",
        )
        voice_required = bool(narration_text and narration_text.strip()) or any(
            scene.dialogues for scene in movie_scenes
        )
        if voice_required:
            await self._update_job(
                movie_id,
                progress=25,
                voice_status="generating",
                message="Scene assets validated; generating dialogue and narration.",
            )
            if self.voice_service.provider.name == "placeholder":
                await self._update_job(
                    movie_id,
                    status="failed",
                    progress=100,
                    video_url=None,
                    voice_status="failed",
                    message=(
                        "Voice generation failed: the configured voice provider "
                        "does not create audio files."
                    ),
                )
                return
            try:
                await self._generate_movie_voice(
                    movie_scenes,
                    story_id=story_id,
                    narration_text=narration_text,
                )
            except Exception as exc:
                logger.exception("Movie voice generation failed for movie %s", movie_id)
                await self._update_job(
                    movie_id,
                    status="failed",
                    progress=100,
                    video_url=None,
                    voice_status="failed",
                    message=f"Voice generation failed: {exc}",
                )
                return
            await self._update_job(
                movie_id,
                progress=40,
                voice_status="generated",
            )
        else:
            await self._update_job(movie_id, voice_status="not_required")

        if audio_enabled:
            await self._update_job(
                movie_id,
                progress=50,
                audio_status="generating",
                message="Generating scene audio assets.",
            )
            try:
                await self._generate_movie_scene_audio(movie_id, movie_scenes)
            except Exception as exc:
                logger.exception(
                    "Movie scene audio generation failed for movie %s",
                    movie_id,
                )
                await self._update_job(
                    movie_id,
                    status="failed",
                    progress=100,
                    video_url=None,
                    audio_status="failed",
                    message=f"Scene audio generation failed: {exc}",
                )
                return
            await self._update_job(
                movie_id,
                progress=75,
                audio_status="generated",
            )
        await self._update_job(
            movie_id,
            progress=85,
            message="Assembling the final movie.",
        )

        try:
            assembly_request = self._build_assembly_request(
                movie_id=movie_id,
                story_id=story_id or (
                    movie_scenes[0].story_id if movie_scenes else None
                ),
                title=title,
                scenes=movie_scenes,
                fps=fps,
                resolution=resolution,
            )
            result = await asyncio.to_thread(
                self.movie_assembler.assemble,
                assembly_request,
            )
            logger.info(
                "Assembled final movie path=%s size_bytes=%s",
                result.output_path,
                result.output_path.stat().st_size,
            )
            media_root = settings.MEDIA_ROOT.resolve()
            relative_output = result.output_path.resolve().relative_to(media_root)
            video_url = f"/generated/{relative_output.as_posix()}"
            logger.info(
                "Movie render HTTP response movie_id=%s video_url=%s",
                movie_id,
                video_url,
            )
            await self._update_job(
                movie_id,
                status="completed",
                progress=100,
                video_url=video_url,
                duration_seconds=result.duration_seconds,
                width=result.width,
                height=result.height,
                fps=result.fps,
                message=(
                    "Movie assembled successfully."
                    if audio_enabled
                    else "Movie assembled successfully; scene audio is unavailable."
                ),
            )
        except Exception as exc:
            logger.exception("Movie assembly failed for movie %s", movie_id)
            await self._update_job(
                movie_id,
                status="failed",
                progress=100,
                video_url=None,
                message=f"Movie assembly failed: {exc}",
            )

    async def _generate_movie_voice(
        self,
        scenes: Sequence[Scene],
        *,
        story_id: Optional[str],
        narration_text: Optional[str],
    ) -> None:
        if not any(scene.dialogues for scene in scenes) and narration_text:
            if not scenes:
                raise RuntimeError("A narration track requires at least one scene.")
            scenes[0].dialogues.append(
                DialogueLine(
                    character_name="Narrator",
                    text=narration_text.strip(),
                )
            )

        for scene in scenes:
            updated_dialogues = []
            for index, dialogue in enumerate(scene.dialogues):
                existing_path = self._resolve_public_voice_path(dialogue.audio_url)
                if existing_path is not None and self._is_valid_pcm_wav(existing_path):
                    updated_dialogues.append(dialogue)
                    continue

                result = await self.voice_service.generate_speech(
                    character_name=dialogue.character_name,
                    dialogue_text=dialogue.text,
                    character_id=f"{scene.scene_number}-{index + 1}",
                    voice_name=dialogue.character_name,
                    metadata={
                        "story_id": story_id,
                        "scene_number": scene.scene_number,
                        "dialogue_index": index + 1,
                    },
                )
                output_path = result.output_path
                if (
                    result.status != "generated"
                    or output_path is None
                    or not output_path.is_file()
                    or output_path.stat().st_size <= 0
                ):
                    detail = result.message or (
                        "The voice provider returned no validated WAV output."
                    )
                    raise RuntimeError(detail)
                if not self._is_valid_pcm_wav(output_path):
                    raise RuntimeError(
                        f"Voice provider returned an invalid WAV file: {output_path}"
                    )

                audio_url = self._public_voice_url(output_path)
                updated_dialogues.append(
                    dialogue.model_copy(update={"audio_url": audio_url})
                )

            scene.dialogues = updated_dialogues
            await self._persist_scene_dialogues(scene)

    @staticmethod
    def _is_valid_pcm_wav(path: Path) -> bool:
        try:
            with wave.open(str(path), "rb") as wav_file:
                return (
                    wav_file.getnchannels() > 0
                    and wav_file.getframerate() > 0
                    and wav_file.getnframes() > 0
                    and wav_file.getsampwidth() == 2
                    and wav_file.getcomptype() == "NONE"
                )
        except (OSError, wave.Error):
            return False

    @staticmethod
    def _resolve_public_voice_path(audio_url: Optional[str]) -> Optional[Path]:
        if not audio_url or not audio_url.startswith("/generated/voice/"):
            return None
        path = (settings.MEDIA_ROOT / audio_url.removeprefix("/generated/")).resolve()
        try:
            path.relative_to((settings.MEDIA_ROOT / "voice").resolve())
        except ValueError:
            return None
        return path if path.is_file() else None

    @staticmethod
    def _public_voice_url(output_path: Path) -> str:
        resolved_path = output_path.resolve()
        try:
            relative_path = resolved_path.relative_to(settings.MEDIA_ROOT.resolve())
        except ValueError as exc:
            raise RuntimeError(
                "Generated voice audio is outside the public media directory."
            ) from exc
        if not relative_path.parts or relative_path.parts[0] != "voice":
            raise RuntimeError(
                "Generated voice audio must be stored under generated/voice."
            )
        return f"/generated/{relative_path.as_posix()}"

    async def _persist_scene_dialogues(self, scene: Scene) -> None:
        if scene.id is None:
            return
        try:
            async with AsyncSessionLocal() as db:
                stored_scene = await db.get(DBScene, scene.id)
                if stored_scene is None:
                    raise RuntimeError(
                        f"Scene {scene.scene_number} disappeared before voice audio could be saved."
                    )
                stored_scene.dialogues = [
                    dialogue.model_dump(exclude_none=True)
                    for dialogue in scene.dialogues
                ]
                await db.commit()
        except SQLAlchemyError as exc:
            logger.exception(
                "Could not persist generated voice tracks for scene %s",
                scene.scene_number,
            )
            raise RuntimeError(
                f"Generated voice tracks for scene {scene.scene_number} "
                "could not be saved."
            ) from exc

    def _build_assembly_request(
        self,
        *,
        movie_id: str,
        story_id: Optional[str],
        title: str,
        scenes: Sequence[Scene],
        fps: int,
        resolution: str,
    ) -> MovieAssemblyRequest:
        if not story_id:
            raise MovieAssemblyError("A story ID is required for movie assembly.")

        audio_by_scene = {
            int(item["scene_number"]): item["audio"]
            for item in self._movie_audio_results.get(movie_id, [])
        }
        assembly_scenes = []
        for scene in scenes:
            if not scene.video_url:
                raise MovieAssemblyError(
                    f"Scene {scene.scene_number} has no generated video clip. "
                    "Storyboard images are previews and cannot be used as movie content."
                )
            voice_tracks = [
                MovieAudioAsset(path=dialogue.audio_url)
                for dialogue in scene.dialogues
                if dialogue.audio_url
            ]
            ambience_tracks = []
            sound_effect_tracks = []
            music_tracks = []
            generated_audio = audio_by_scene.get(scene.scene_number, {})
            audio_path = generated_audio.get("output_path")
            if generated_audio.get("status") == "generated" and audio_path:
                audio_asset = MovieAudioAsset(path=audio_path)
                audio_type = generated_audio.get("audio_type")
                if audio_type == "ambience":
                    ambience_tracks.append(audio_asset)
                elif audio_type == "sound_effect":
                    sound_effect_tracks.append(audio_asset)
                elif audio_type in {"music", "procedural_music"}:
                    music_tracks.append(audio_asset)

            assembly_scenes.append(
                MovieSceneAssets(
                    scene_number=scene.scene_number,
                    duration_seconds=scene.duration_seconds,
                    video_path=scene.video_url,
                    voice_tracks=voice_tracks,
                    ambience_tracks=ambience_tracks,
                    sound_effect_tracks=sound_effect_tracks,
                    music_tracks=music_tracks,
                    transition_to_next=getattr(
                        scene,
                        "transition_to_next",
                        "cut",
                    ),
                )
            )

        return MovieAssemblyRequest(
            movie_id=movie_id,
            story_id=story_id,
            title=title,
            scenes=assembly_scenes,
            fps=fps,
            resolution=resolution,
            output_path=self.movies_dir / f"{movie_id}.mp4",
        )

    async def _generate_movie_scene_audio(
        self,
        movie_id: str,
        scenes: Sequence[Scene],
    ) -> None:
        results = self._movie_audio_results.setdefault(movie_id, [])
        for scene in scenes:
            try:
                result = await self.audio_service.generate_scene_audio(scene)
            except Exception as exc:
                logger.exception(
                    "Scene audio generation failed for movie %s scene %s",
                    movie_id,
                    scene.scene_number,
                )
                result = AudioGenerationResult(
                    provider=self.audio_service.provider.name,
                    status="failed",
                    audio_type=None,
                    metadata={"scene_number": scene.scene_number},
                    error=f"Scene audio generation failed: {exc}",
                )
            results.append(
                {
                    "scene_number": scene.scene_number,
                    "scene_id": scene.id,
                    "audio": result.model_dump(mode="json"),
                }
            )
            if result.status != "generated":
                raise RuntimeError(
                    result.error
                    or "The audio provider returned no generated media."
                )
            output_path = result.output_path
            if (
                output_path is None
                or not output_path.is_file()
                or output_path.stat().st_size <= 0
                or not self._is_valid_pcm_wav(output_path)
            ):
                raise RuntimeError(
                    f"Scene {scene.scene_number} audio output is missing or invalid."
                )
