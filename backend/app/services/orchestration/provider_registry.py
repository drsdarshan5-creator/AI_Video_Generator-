from typing import Any, Dict, Iterable

from ...config import settings
from ..ai import list_available_providers
from ..audio_providers import list_audio_providers
from ..image_providers import list_image_providers
from ..video_providers import list_video_providers
from ..voice_providers import list_voice_providers
from .provider_router import resolve_provider


_DISPLAY_NAMES = {
    "ai_audio": "AudioLDM 2",
    "cogvideox": "CogVideoX",
    "local_audio": "Procedural audio",
    "local_llm": "Local language model",
    "onnx_directml": "Stable Diffusion 1.5 ONNX",
    "piper_onnx": "Piper ONNX",
    "placeholder": "Placeholder",
    "rule_based": "Rule-based story analysis",
}

_PROVIDER_LISTS = {
    "story": list_available_providers,
    "image": list_image_providers,
    "video": list_video_providers,
    "voice": list_voice_providers,
    "audio": list_audio_providers,
}

_CONFIGURED_NAMES = {
    "story": lambda: settings.STORY_ANALYZER_PROVIDER,
    "image": lambda: settings.IMAGE_PROVIDER,
    "video": lambda: settings.VIDEO_PROVIDER,
    "voice": lambda: settings.VOICE_PROVIDER,
    "audio": lambda: settings.AUDIO_PROVIDER,
}


def _provider_status(capability: str, name: str) -> Dict[str, Any]:
    try:
        provider = resolve_provider(capability, name)
        if name == "placeholder":
            return {
                "id": name,
                "label": _DISPLAY_NAMES.get(name, name),
                "status": "unavailable",
                "available": False,
                "message": "This provider does not generate real media.",
            }

        available = bool(provider.is_available())
        message = None
        if not available:
            availability_error = getattr(provider, "get_availability_error", None)
            message = (
                availability_error()
                if callable(availability_error)
                else "This provider is not ready in the current environment."
            )
        return {
            "id": name,
            "label": _DISPLAY_NAMES.get(name, name),
            "status": "configured" if available else "unavailable",
            "available": available,
            "message": message,
        }
    except Exception as exc:
        return {
            "id": name,
            "label": _DISPLAY_NAMES.get(name, name),
            "status": "unavailable",
            "available": False,
            "message": str(exc),
        }


def _capability_status(capability: str, provider_names: Iterable[str]) -> Dict[str, Any]:
    providers = [
        _provider_status(capability, name)
        for name in sorted(set(provider_names))
    ]
    return {
        "configured": _CONFIGURED_NAMES[capability](),
        "providers": providers,
    }


def get_provider_catalog() -> Dict[str, Any]:
    """Return readiness and safe runtime details for the Advanced Settings UI."""
    capabilities = {
        capability: _capability_status(capability, list_providers())
        for capability, list_providers in _PROVIDER_LISTS.items()
    }

    return {
        "capabilities": capabilities,
        "runtime": {
            "image_model": "Stable Diffusion 1.5 ONNX",
            "image_size": f"{settings.IMAGE_WIDTH}x{settings.IMAGE_HEIGHT}",
            "video_model": settings.COGVIDEOX_MODEL_ID,
            "video_size": f"{settings.COGVIDEOX_WIDTH}x{settings.COGVIDEOX_HEIGHT}",
            "video_fps": settings.COGVIDEOX_FPS,
            "video_frames": settings.COGVIDEOX_FRAMES,
            "inference_steps": settings.COGVIDEOX_STEPS,
            "scheduler": settings.COGVIDEOX_SCHEDULER,
            "dtype": settings.COGVIDEOX_DTYPE,
            "offload": settings.COGVIDEOX_CPU_OFFLOAD,
            "device": "CUDA",
            "voice_model": "Piper ONNX",
            "audio_model": settings.AI_AUDIO_MODEL_ID,
        },
    }
