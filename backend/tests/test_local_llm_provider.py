import json

import httpx
import pytest

from app.services.ai import (
    LocalLLMStoryProvider,
    ProviderExecutionError,
    ProviderNotAvailableError,
    validate_structured_output,
)
from app.services.ai.local_llm_provider import plan_scene_count


STORY = {
    "title": "Flour and Fire",
    "logline": "A night-shift baker must save her shop from a rival.",
    "synopsis": "Maya fights to keep her late father's bakery open.",
    "theme": "Legacy",
    "tone": "Warm",
    "characters": [
        {
            "name": "Maya",
            "role": "Protagonist",
            "description": "A stubborn young baker.",
            "personality": "Determined, witty",
            "appearance_description": "curly black hair, freckles, slim build",
            "age_range": "mid-20s",
            "clothing_style": "flour-dusted apron over a red sweater",
        },
        {"name": "maya", "role": "Duplicate", "description": "dup"},
        {"name": "  ", "role": "Blank"},
    ],
    "scenes": [
        {
            "interior_exterior": "INT",
            "location": "Bakery Kitchen",
            "time_of_day": "night",
            "mood": "Tense",
            "lighting": "Warm oven glow",
            "weather": "Indoors",
            "action_description": "Maya kneads dough alone.",
            "visual_prompt": "young woman with curly black hair kneading dough, warm oven glow",
            "shot_type": "Medium shot",
            "camera_movement": "Slow push-in",
            "duration_seconds": 500,
            "dialogues": [
                {"character_name": "Maya", "text": "Not tonight."},
                {"character_name": "Maya", "text": "   "},
            ],
        },
        {"interior_exterior": "EXT", "location": "Street", "action_description": "", "dialogues": []},
    ],
}


def _provider(handler):
    return LocalLLMStoryProvider(
        base_url="http://ollama.test",
        model_name="test-model",
        transport=httpx.MockTransport(handler),
    )


def _ok(content):
    def handler(request):
        return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})
    return handler


@pytest.mark.anyio
async def test_analyze_sends_schema_request_and_normalizes_output():
    captured = {}

    def handler(request):
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"content": json.dumps(STORY)}})

    result = await _provider(handler).analyze(
        "A baker fights to save her shop.", genre="Drama", target_duration_minutes=1
    )

    body = captured["body"]
    assert captured["url"] == "http://ollama.test/api/chat"
    assert body["model"] == "test-model"
    assert body["stream"] is False
    assert body["format"]["required"][-2:] == ["characters", "scenes"]
    assert "exactly 8 scenes" in body["messages"][1]["content"]
    scenes_schema = body["format"]["properties"]["scenes"]
    assert scenes_schema["minItems"] == scenes_schema["maxItems"] == 8
    assert "A baker fights to save her shop." in body["messages"][1]["content"]

    validate_structured_output(result)
    assert result["provider"] == "local_llm"
    assert result["genre"] == "Drama"
    assert [c["name"] for c in result["characters"]] == ["Maya"]
    maya = result["characters"][0]
    assert maya["id"] == "char-1"
    assert "curly black hair" in maya["visual_prompt"]

    assert len(result["scenes"]) == 1  # scene without action is dropped
    scene = result["scenes"][0]
    assert scene["scene_number"] == 1
    assert scene["time_of_day"] == "NIGHT"
    assert scene["heading"] == "INT. BAKERY KITCHEN - NIGHT"
    assert scene["duration_seconds"] == 60  # clamped
    assert scene["dialogues"] == [{"character_name": "Maya", "text": "Not tonight."}]


@pytest.mark.anyio
async def test_missing_model_reports_pull_command():
    provider = _provider(lambda request: httpx.Response(404, json={"error": "model not found"}))
    with pytest.raises(ProviderNotAvailableError, match="ollama pull test-model"):
        await provider.analyze("A valid story premise")


@pytest.mark.anyio
async def test_connection_error_is_not_available():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ProviderNotAvailableError, match="Ollama"):
        await _provider(handler).analyze("A valid story premise")


@pytest.mark.anyio
async def test_malformed_json_is_execution_error():
    with pytest.raises(ProviderExecutionError, match="malformed JSON"):
        await _provider(_ok("{not json")).analyze("A valid story premise")


@pytest.mark.anyio
async def test_output_without_scenes_is_rejected():
    story = {**STORY, "scenes": []}
    with pytest.raises(ProviderExecutionError, match="scenes"):
        await _provider(_ok(json.dumps(story))).analyze("A valid story premise")


@pytest.mark.anyio
async def test_server_error_is_execution_error():
    provider = _provider(lambda request: httpx.Response(500, text="boom"))
    with pytest.raises(ProviderExecutionError, match="HTTP 500"):
        await provider.analyze("A valid story premise")


@pytest.mark.parametrize(
    ("minutes", "expected"),
    [(1, 8), (2, 15), (3, 22), (10, 24)],
)
def test_scene_count_scales_with_duration_and_is_bounded(minutes, expected):
    assert plan_scene_count(minutes) == expected


@pytest.mark.anyio
async def test_long_fields_are_clipped_to_database_column_sizes():
    long_role = "The shy but quietly determined baker and reluctant protagonist " * 3
    story = json.loads(json.dumps(STORY))
    story["characters"][0]["role"] = long_role
    story["scenes"][0]["mood"] = "Tense and anxious " * 10
    story["scenes"][0]["location"] = "Very long location name " * 20

    result = await _provider(_ok(json.dumps(story))).analyze("A valid story premise")

    role = result["characters"][0]["role"]
    assert len(role) <= 100 and long_role.startswith(role)
    scene = result["scenes"][0]
    assert len(scene["mood"]) <= 100
    assert len(scene["heading"]) <= 255
