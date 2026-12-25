from typing import Any, Optional

from ...config import settings
from ..ai import get_provider as get_story_provider
from ..audio_providers import get_audio_provider
from ..image_providers import get_image_provider
from ..video_providers import get_video_provider
from ..voice_providers import get_voice_provider


_PROVIDER_FACTORIES = {
    "story": get_story_provider,
    "image": get_image_provider,
    "video": get_video_provider,
    "voice": get_voice_provider,
    "audio": get_audio_provider,
}

_CONFIGURED_PROVIDERS = {
    "story": lambda: settings.STORY_ANALYZER_PROVIDER,
    "image": lambda: settings.IMAGE_PROVIDER,
    "video": lambda: settings.VIDEO_PROVIDER,
    "voice": lambda: settings.VOICE_PROVIDER,
    "audio": lambda: settings.AUDIO_PROVIDER,
}


def resolve_provider(capability: str, name: Optional[str] = None) -> Any:
    """Resolve through the existing capability-specific provider registry."""
    factory = _PROVIDER_FACTORIES.get(capability)
    if factory is None:
        raise ValueError(f"Unknown provider capability '{capability}'.")
    selected_name = name or _CONFIGURED_PROVIDERS[capability]()
    return factory(selected_name)
