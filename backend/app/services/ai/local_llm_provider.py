"""Story analysis through a local LLM served by Ollama.

The backend talks to Ollama's HTTP API and asks for output constrained to a
JSON schema, so no model runtime is loaded into the FastAPI process. By default
the model is unloaded right after each request (``keep_alive=0``) to leave GPU
memory free for the image, video and audio providers.
"""
import json
import logging
from typing import Any, Dict, List, Optional

import httpx

from ...config import settings
from ..cinematic_intelligence import build_character_visual_prompt
from .base import (
    BaseStoryLLMProvider,
    ProviderExecutionError,
    ProviderNotAvailableError,
)

logger = logging.getLogger(__name__)

# Rough length of one generated shot; used to size the scene list.
TARGET_SECONDS_PER_SCENE = 8
MIN_SCENES = 3
MAX_SCENES = 24
MAX_SCENE_SECONDS = 60
TIME_OF_DAY_VALUES = ["DAY", "NIGHT", "DAWN", "DUSK", "MORNING", "EVENING"]


def plan_scene_count(target_duration_minutes: int) -> int:
    """Scene count for a target runtime, bounded so one LLM call stays reliable."""
    target_seconds = max(1, target_duration_minutes) * 60
    return max(MIN_SCENES, min(MAX_SCENES, round(target_seconds / TARGET_SECONDS_PER_SCENE)))


def _string(description: str) -> Dict[str, Any]:
    return {"type": "string", "description": description}


def build_story_schema(scene_count: Optional[int] = None) -> Dict[str, Any]:
    """JSON schema passed to Ollama's structured-output ``format`` option.

    With ``scene_count`` the scene array length is enforced by constrained decoding;
    small models otherwise tend to stop after one or two scenes.
    """
    character = {
        "type": "object",
        "properties": {
            "name": _string("Character's name as used in dialogue"),
            "role": _string("Narrative role in 1-4 words, e.g. Protagonist, Antagonist, Mentor"),
            "description": _string("One or two sentences of background and motivation"),
            "personality": _string("Key traits and mannerisms"),
            "appearance_description": _string(
                "Concrete, reusable physical look: face, hair, build, ethnicity, distinguishing features"
            ),
            "age_range": _string("e.g. early-20s, mid-40s"),
            "clothing_style": _string("Outfit worn throughout the film"),
        },
        "required": [
            "name", "role", "description", "personality",
            "appearance_description", "age_range", "clothing_style",
        ],
    }
    dialogue = {
        "type": "object",
        "properties": {
            "character_name": _string("Exactly matches a character name"),
            "text": _string("The spoken line"),
        },
        "required": ["character_name", "text"],
    }
    scene = {
        "type": "object",
        "properties": {
            "interior_exterior": {
                "type": "string",
                "enum": ["INT", "EXT"],
                "description": "INT for indoor scenes, EXT for outdoor scenes",
            },
            "location": _string("Short location name, e.g. Bakery Kitchen"),
            "time_of_day": {"type": "string", "enum": TIME_OF_DAY_VALUES},
            "mood": _string("Emotional tone of the scene in 1-4 words"),
            "lighting": _string("Lighting description"),
            "weather": _string("Weather or environment conditions, or 'Indoors'"),
            "action_description": _string(
                "What happens on screen in 1-3 sentences, naming the characters present"
            ),
            "visual_prompt": _string(
                "Image-generation prompt under 45 words: subject first (character "
                "appearance and clothing), then action, setting, lighting, camera framing"
            ),
            "shot_type": _string("e.g. Wide establishing shot, Medium shot, Close-up"),
            "camera_movement": _string("A few words, e.g. Static, Slow push-in, Pan left"),
            "duration_seconds": {"type": "integer", "minimum": 2, "maximum": MAX_SCENE_SECONDS},
            "dialogues": {"type": "array", "items": dialogue},
        },
        "required": [
            "interior_exterior", "location", "time_of_day", "mood", "lighting", "weather",
            "action_description", "visual_prompt", "shot_type", "camera_movement",
            "duration_seconds", "dialogues",
        ],
    }
    scenes_schema: Dict[str, Any] = {"type": "array", "items": scene, "minItems": 1}
    if scene_count:
        scenes_schema.update(minItems=scene_count, maxItems=scene_count)
    return {
        "type": "object",
        "properties": {
            "title": _string("Short film title"),
            "logline": _string("One-sentence hook stating protagonist, goal and conflict"),
            "synopsis": _string("A short paragraph covering beginning, middle and end"),
            "theme": _string("Central theme"),
            "tone": _string("Overall tone in a few words"),
            "characters": {"type": "array", "items": character, "minItems": 1},
            "scenes": scenes_schema,
        },
        "required": ["title", "logline", "synopsis", "theme", "tone", "characters", "scenes"],
    }


SYSTEM_PROMPT = (
    "You are an experienced screenwriter and film director. Turn the user's story "
    "premise into a short film breakdown. Stay faithful to the premise: use its "
    "characters, setting, era and events, and invent only what is missing. Keep "
    "every character's appearance and clothing consistent across scenes. Dialogue "
    "must be short, natural and spoken only by listed characters; scenes may have "
    "no dialogue. Write each visual_prompt so an image model can draw the shot on "
    "its own: describe characters by appearance, never by name alone. Respond only "
    "with JSON matching the provided schema."
)


def build_user_prompt(premise: str, genre: str, target_duration_minutes: int) -> str:
    scene_count = plan_scene_count(target_duration_minutes)
    total_seconds = max(1, target_duration_minutes) * 60
    return (
        f"Genre: {genre}\n"
        f"Target runtime: about {total_seconds} seconds\n"
        f"Write exactly {scene_count} scenes in story order, with durations that "
        f"add up to roughly the target runtime.\n\n"
        f"Premise:\n{premise.strip()}"
    )


def _text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


# Column sizes in app/models/db_models.py; longer model output would make the
# story insert fail, so short fields are clipped at a word boundary.
FIELD_LIMITS = {
    "name": 120,
    "role": 100,
    "title": 255,
    "theme": 255,
    "tone": 100,
    "location": 200,  # leaves room for "INT. " and " - DUSK" in the 255-char heading
    "mood": 100,
    "lighting": 255,
    "camera_movement": 100,
}


def _short(value: Any, field: str) -> str:
    """Text clipped to the database column size for ``field``."""
    text = _text(value)
    limit = FIELD_LIMITS[field]
    if len(text) <= limit:
        return text
    clipped = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return clipped or text[:limit]


def _build_heading(
    interior_exterior: str, location: Optional[str], time_of_day: Optional[str], number: int
) -> str:
    """Compose a screenplay slugline such as ``INT. BAKERY KITCHEN - NIGHT``."""
    if not location:
        return f"SCENE {number}"
    prefix = "INT." if interior_exterior.upper().startswith("INT") else "EXT."
    heading = f"{prefix} {location.upper()}"
    return f"{heading} - {time_of_day}" if time_of_day else heading


class LocalLLMStoryProvider(BaseStoryLLMProvider):
    """Story analyzer backed by a local Ollama model with JSON-schema output."""

    provider_name: str = "local_llm"

    def __init__(
        self,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self.base_url = (base_url or settings.LOCAL_LLM_BASE_URL).rstrip("/")
        self.model_name = model_name or settings.LOCAL_LLM_MODEL
        self._transport = transport

    def is_available(self) -> bool:
        """Return whether the Ollama server answers; the model is checked per request."""
        try:
            response = httpx.get(f"{self.base_url}/api/version", timeout=2.0)
            return response.status_code == 200
        except httpx.HTTPError:
            return False

    async def analyze(
        self,
        prompt: str,
        genre: str = "Cinematic Drama",
        target_duration_minutes: int = 1,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        raw = await self._chat(
            SYSTEM_PROMPT,
            build_user_prompt(prompt, genre, target_duration_minutes),
            build_story_schema(plan_scene_count(target_duration_minutes)),
        )
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProviderExecutionError(
                "The local LLM returned malformed JSON. Try again or use a larger model."
            ) from exc
        return self._normalize(parsed, genre)

    async def _chat(self, system_prompt: str, user_prompt: str, schema: Dict[str, Any]) -> str:
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "format": schema,
            "stream": False,
            "keep_alive": settings.LOCAL_LLM_KEEP_ALIVE,
            "options": {
                "temperature": settings.LOCAL_LLM_TEMPERATURE,
                "num_ctx": settings.LOCAL_LLM_CONTEXT_SIZE,
            },
        }
        if settings.LOCAL_LLM_THINK is not None:
            payload["think"] = settings.LOCAL_LLM_THINK

        try:
            async with httpx.AsyncClient(
                transport=self._transport,
                timeout=settings.LOCAL_LLM_TIMEOUT_SECONDS,
            ) as client:
                response = await client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.ConnectError as exc:
            raise ProviderNotAvailableError(
                f"Cannot reach Ollama at {self.base_url}. Install Ollama and make sure it is "
                "running, or set STORY_ANALYZER_PROVIDER=rule_based."
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderExecutionError(
                f"The local LLM did not finish within {settings.LOCAL_LLM_TIMEOUT_SECONDS} "
                "seconds. Try a shorter target duration or a smaller model."
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderExecutionError(f"Request to Ollama failed: {exc}") from exc

        if response.status_code == 404:
            raise ProviderNotAvailableError(
                f"Ollama model '{self.model_name}' is not installed. "
                f"Run: ollama pull {self.model_name}"
            )
        if response.status_code != 200:
            detail = response.text[:300]
            raise ProviderExecutionError(
                f"Ollama returned HTTP {response.status_code}: {detail}"
            )

        try:
            content = response.json()["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ProviderExecutionError("Ollama returned an unexpected response.") from exc
        if not isinstance(content, str) or not content.strip():
            raise ProviderExecutionError("The local LLM returned an empty response.")
        return content

    def _normalize(self, data: Any, genre: str) -> Dict[str, Any]:
        """Coerce model output into the application's structured story contract."""
        if not isinstance(data, dict):
            raise ProviderExecutionError("The local LLM did not return a JSON object.")

        characters: List[Dict[str, Any]] = []
        seen_names = set()
        for item in data.get("characters") or []:
            if not isinstance(item, dict):
                continue
            name = _short(item.get("name"), "name")
            if not name or name.casefold() in seen_names:
                continue
            seen_names.add(name.casefold())
            character = {
                "id": f"char-{len(characters) + 1}",
                "name": name,
                "role": _short(item.get("role"), "role") or "Supporting",
                "description": _text(item.get("description")),
                "personality": _text(item.get("personality")) or None,
                "appearance_description": _text(item.get("appearance_description")) or None,
                "age_range": _text(item.get("age_range")) or None,
                "clothing_style": _text(item.get("clothing_style")) or None,
                "voice_name": "Default Narrator",
                "voice_id": None,
            }
            character["visual_prompt"] = build_character_visual_prompt(character)
            characters.append(character)

        scenes: List[Dict[str, Any]] = []
        for item in data.get("scenes") or []:
            if not isinstance(item, dict):
                continue
            action = _text(item.get("action_description"))
            if not action:
                continue
            number = len(scenes) + 1
            location = _short(item.get("location"), "location") or None
            time_of_day = _text(item.get("time_of_day")).upper() or None
            heading = _build_heading(
                _text(item.get("interior_exterior")), location, time_of_day, number
            )
            visual_prompt = _text(item.get("visual_prompt")) or action
            try:
                duration = int(item.get("duration_seconds") or TARGET_SECONDS_PER_SCENE)
            except (TypeError, ValueError):
                duration = TARGET_SECONDS_PER_SCENE
            dialogues = [
                {"character_name": _short(line.get("character_name"), "name"), "text": _text(line.get("text"))}
                for line in item.get("dialogues") or []
                if isinstance(line, dict)
                and _text(line.get("character_name"))
                and _text(line.get("text"))
            ]
            scenes.append({
                "scene_number": number,
                "heading": heading,
                "location": location,
                "time_of_day": time_of_day,
                "mood": _short(item.get("mood"), "mood") or None,
                "lighting": _short(item.get("lighting"), "lighting") or None,
                "weather": _text(item.get("weather")) or None,
                "action_description": action,
                "visual_prompt": visual_prompt,
                "shot_type": _text(item.get("shot_type")) or "Medium shot",
                "camera_movement": _short(item.get("camera_movement"), "camera_movement") or "Static shot",
                "duration_seconds": max(1, min(MAX_SCENE_SECONDS, duration)),
                "dialogues": dialogues,
            })

        if not characters:
            raise ProviderExecutionError("The local LLM did not return any characters.")
        if not scenes:
            raise ProviderExecutionError("The local LLM did not return any scenes.")

        return {
            "title": _short(data.get("title"), "title") or "Untitled Story",
            "logline": _text(data.get("logline")),
            "synopsis": _text(data.get("synopsis")) or None,
            "theme": _short(data.get("theme"), "theme") or None,
            "tone": _short(data.get("tone"), "tone") or None,
            "genre": genre,
            "characters": characters,
            "scenes": scenes,
            "provider": self.provider_name,
        }

    # The abstract per-step hooks are not used by the analyzer service; the
    # whole breakdown is produced in one structured request.
    def extract_characters(self, prompt: str, genre: str) -> list:
        raise NotImplementedError("LocalLLMStoryProvider produces characters via analyze().")

    def generate_scenes(self, prompt: str, characters: list, duration_minutes: int, genre: str) -> list:
        raise NotImplementedError("LocalLLMStoryProvider produces scenes via analyze().")

    def get_structured_output_schema(self) -> Dict[str, Any]:
        return build_story_schema()
