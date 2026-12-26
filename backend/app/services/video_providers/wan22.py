"""Wan 2.2 TI2V-5B scene-video provider.

Generation runs in an isolated Python environment (``.venv-video-wan22``) via
``wan22_worker.py`` so the FastAPI process never imports torch or diffusers.
When the request carries a storyboard image the clip is generated
image-to-video, which keeps characters and sets consistent with the storyboard.
"""
import asyncio
import json
import logging
import math
import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from ...config import BASE_DIR, Settings, settings
from .base import (
    BaseVideoProvider,
    ProviderExecutionError,
    VideoGenerationRequest,
    VideoGenerationResult,
)

logger = logging.getLogger(__name__)

MIN_FRAMES = 5
DIMENSION_MULTIPLE = 32
# Storyboards from the placeholder image provider are text cards, not pictures;
# animating them produces artifacts, so those scenes use text-to-video instead.
PLACEHOLDER_IMAGE_NAME = re.compile(r"^scene_\d+_[0-9a-f]{6}\.png$")


def frames_for_duration(duration_seconds: float, fps: float, max_frames: int) -> int:
    """Nearest Wan-compatible frame count (4n+1) for a duration, within limits."""
    target = max(MIN_FRAMES, round(duration_seconds * fps))
    frames = 4 * round((target - 1) / 4) + 1
    return max(MIN_FRAMES, min(max_frames, frames))


class Wan22VideoProvider(BaseVideoProvider):
    """Run Wan 2.2 TI2V-5B in its isolated environment on explicit requests."""

    name = "wan22"
    supports_image_input = True
    _generation_lock = asyncio.Lock()

    def __init__(self, config: Optional[Settings] = None) -> None:
        self.config = config if config is not None else settings
        self.python_path = self._resolve_path(self.config.WAN22_PYTHON_PATH)
        self.worker_path = Path(__file__).with_name("wan22_worker.py").resolve()
        self.output_dir = self._resolve_path(self.config.WAN22_OUTPUT_DIR)
        self.media_root = self._resolve_path(self.config.MEDIA_ROOT)
        self.model_path = (
            self._resolve_path(self.config.WAN22_MODEL_PATH)
            if self.config.WAN22_MODEL_PATH is not None
            else None
        )
        self.cache_dir = (
            self._resolve_path(self.config.WAN22_CACHE_DIR)
            if self.config.WAN22_CACHE_DIR is not None
            else None
        )

    @staticmethod
    def _resolve_path(path: Path) -> Path:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = BASE_DIR / candidate
        return candidate.resolve()

    def is_available(self) -> bool:
        """Check only the isolated interpreter and worker, never load ML modules."""
        return self.python_path.is_file() and self.worker_path.is_file()

    def _resolve_image(self, request: VideoGenerationRequest) -> Optional[Path]:
        """Local storyboard image for image-to-video, or None for text-to-video."""
        if not self.config.WAN22_USE_STORYBOARD_IMAGE:
            return None
        if request.image_path is not None:
            image_path = self._resolve_path(request.image_path)
        elif request.image_url:
            url_path = request.image_url.split("?", 1)[0]
            if not url_path.startswith("/generated/"):
                raise ValueError("Wan 2.2 image input must be a local /generated/ URL.")
            image_path = (self.media_root / url_path[len("/generated/"):]).resolve()
        else:
            return None

        if not image_path.is_relative_to(self.media_root):
            raise ValueError("Wan 2.2 image input must be inside the generated media directory.")
        if not image_path.is_file():
            raise ValueError(f"Wan 2.2 image input does not exist: {image_path.name}")
        if PLACEHOLDER_IMAGE_NAME.match(image_path.name):
            logger.info("Skipping placeholder storyboard %s; using text-to-video.", image_path.name)
            return None
        return image_path

    def _generation_parameters(self, request: VideoGenerationRequest) -> Dict[str, Any]:
        width = request.width if request.width is not None else self.config.WAN22_WIDTH
        height = request.height if request.height is not None else self.config.WAN22_HEIGHT
        for label, value in (("width", width), ("height", height)):
            if value % DIMENSION_MULTIPLE != 0 or not 256 <= value <= 1280:
                raise ValueError(
                    f"Wan 2.2 {label} must be a multiple of 32 between 256 and 1280."
                )

        fps = request.fps if request.fps is not None else self.config.WAN22_FPS
        if not math.isfinite(fps) or not 8 <= fps <= 30:
            raise ValueError("Wan 2.2 FPS must be between 8 and 30.")

        if request.duration_seconds is not None:
            if not math.isfinite(request.duration_seconds):
                raise ValueError("Wan 2.2 duration must be finite.")
            frames = frames_for_duration(
                request.duration_seconds, fps, self.config.WAN22_MAX_FRAMES
            )
        else:
            frames = min(self.config.WAN22_DEFAULT_FRAMES, self.config.WAN22_MAX_FRAMES)

        seed = request.seed if request.seed is not None else self.config.WAN22_SEED
        if seed < 0:
            raise ValueError("Wan 2.2 seed must be non-negative.")

        if self.model_path is not None and not self.model_path.is_dir():
            raise ProviderExecutionError(
                f"Configured Wan 2.2 model path does not exist: {self.model_path}"
            )

        image_path = self._resolve_image(request)
        return {
            "model_id": self.config.WAN22_MODEL_ID.strip(),
            "model_revision": (self.config.WAN22_MODEL_REVISION or "").strip() or None,
            "model_path": str(self.model_path) if self.model_path is not None else None,
            "cache_dir": str(self.cache_dir) if self.cache_dir is not None else None,
            "local_files_only": self.config.WAN22_LOCAL_FILES_ONLY,
            "prompt": request.prompt,
            "negative_prompt": self.config.WAN22_NEGATIVE_PROMPT,
            "image_path": str(image_path) if image_path is not None else None,
            "width": width,
            "height": height,
            "frames": frames,
            "fps": fps,
            "inference_steps": self.config.WAN22_STEPS,
            "guidance_scale": self.config.WAN22_GUIDANCE_SCALE,
            "offload": self.config.WAN22_OFFLOAD,
            "group_offload_use_stream": self.config.WAN22_GROUP_OFFLOAD_USE_STREAM,
            "vae_tiling": self.config.WAN22_VAE_TILING,
            "seed": seed,
        }

    def _output_path(self, request: VideoGenerationRequest) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if request.output_path is None:
            return self.output_dir / f"wan22_{uuid.uuid4().hex}.mp4"
        output_path = self._resolve_path(request.output_path)
        if not output_path.is_relative_to(self.output_dir):
            raise ValueError("Wan 2.2 output path must be inside its configured output directory.")
        if output_path.suffix.lower() != ".mp4":
            raise ValueError("Wan 2.2 output path must use the .mp4 extension.")
        if output_path.exists():
            raise ProviderExecutionError(f"Wan 2.2 output path already exists: {output_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return output_path

    @staticmethod
    def _remove_incomplete_output(output_path: Path) -> None:
        if output_path.exists():
            try:
                output_path.unlink()
            except OSError:
                logger.exception("Could not remove incomplete Wan 2.2 output %s.", output_path)

    async def _run_worker(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            process = await asyncio.create_subprocess_exec(
                str(self.python_path),
                str(self.worker_path),
                cwd=str(BASE_DIR),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env={
                    **os.environ,
                    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                    "TQDM_DISABLE": "1",
                },
            )
        except OSError as exc:
            raise ProviderExecutionError(
                f"Could not start the isolated Wan 2.2 runtime at {self.python_path}: {exc}"
            ) from exc

        try:
            # communicate() drains stdout and stderr together, so a chatty
            # worker cannot block on a full pipe.
            stdout, stderr = await asyncio.wait_for(
                process.communicate(json.dumps(payload).encode("utf-8")),
                timeout=self.config.WAN22_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError as exc:
            if process.returncode is None:
                process.kill()
            await process.communicate()
            raise ProviderExecutionError(
                f"Wan 2.2 exceeded the configured {self.config.WAN22_TIMEOUT_SECONDS}-second timeout."
            ) from exc
        except asyncio.CancelledError:
            if process.returncode is None:
                process.kill()
            await process.communicate()
            raise

        stdout_text = stdout.decode("utf-8", errors="replace").strip()
        stderr_text = stderr.decode("utf-8", errors="replace").strip()
        try:
            response = json.loads(stdout_text.splitlines()[-1] if stdout_text else "")
        except json.JSONDecodeError as exc:
            detail = stderr_text[-4000:] or stdout_text[-1000:] or "No worker output."
            raise ProviderExecutionError(
                f"Isolated Wan 2.2 worker returned invalid output: {detail}"
            ) from exc

        if process.returncode != 0 or not response.get("ok"):
            message = response.get("error") or stderr_text[-4000:]
            raise ProviderExecutionError(
                f"Isolated Wan 2.2 generation failed: {message or 'unknown worker error'}"
            )
        return response

    async def generate_video(self, request: VideoGenerationRequest) -> VideoGenerationResult:
        payload = self._generation_parameters(request)
        if not self.is_available():
            raise ProviderExecutionError(
                "The isolated Wan 2.2 environment is unavailable. Expected Python "
                f"at {self.python_path} and worker at {self.worker_path}."
            )

        output_path = self._output_path(request)
        payload["output_path"] = str(output_path)
        try:
            async with self._generation_lock:
                response = await self._run_worker(payload)

            if not output_path.is_file() or output_path.stat().st_size <= 0:
                raise ProviderExecutionError(
                    "Wan 2.2 worker reported success but produced no non-empty MP4."
                )

            generated = response["result"]
            frames = int(generated["frames"])
            fps = float(generated["fps"])
            metadata = dict(request.metadata)
            metadata.update(
                {
                    "mode": generated.get("mode"),
                    "source_image": Path(payload["image_path"]).name
                    if payload["image_path"]
                    else None,
                    "model_revision": payload["model_revision"],
                    "frames": frames,
                    "inference_steps": payload["inference_steps"],
                    "guidance_scale": payload["guidance_scale"],
                    "offload": generated.get("offload", payload["offload"]),
                    "seed": payload["seed"],
                    "device": generated.get("device"),
                    "dtype": generated.get("dtype"),
                    "gpu": generated.get("gpu"),
                    "gpu_peak_allocated_bytes": generated.get("gpu_peak_allocated_bytes"),
                    "file_size_bytes": output_path.stat().st_size,
                }
            )
            if request.duration_seconds and frames / fps < request.duration_seconds:
                metadata["clip_shorter_than_scene"] = True
            return VideoGenerationResult(
                provider=self.name,
                status="generated",
                output_path=output_path,
                duration_seconds=frames / fps,
                width=int(generated["width"]),
                height=int(generated["height"]),
                fps=fps,
                format="mp4",
                runtime_provider="cuda",
                model=payload["model_id"],
                inference_time_seconds=float(generated["inference_time_seconds"]),
                metadata=metadata,
            )
        except BaseException:
            self._remove_incomplete_output(output_path)
            raise
