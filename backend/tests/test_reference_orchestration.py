from types import SimpleNamespace

import pytest

import app.services.orchestration.reference_orchestrator as reference_module
from app.services.orchestration.reference_orchestrator import ReferenceOrchestrator
from app.services.orchestration.schemas import ReferenceGenerationRequest


@pytest.mark.anyio
async def test_placeholder_image_provider_never_creates_reference_assets(monkeypatch):
    class FakeResult:
        @staticmethod
        def scalar_one_or_none():
            return SimpleNamespace(id="story-1")

    class FakeSession:
        async def execute(self, _statement):
            return FakeResult()

    class PlaceholderProvider:
        provider_name = "placeholder"

        @staticmethod
        def is_available():
            return True

        async def generate_image(self, *_args, **_kwargs):
            raise AssertionError("Placeholder providers must not generate candidates.")

    monkeypatch.setattr(
        reference_module,
        "resolve_provider",
        lambda *_args, **_kwargs: PlaceholderProvider(),
    )

    response = await ReferenceOrchestrator().generate(
        ReferenceGenerationRequest(
            story_id="story-1",
            provider="placeholder",
        ),
        FakeSession(),
    )

    assert response.status == "unavailable"
    assert response.candidates == []
    assert "will not use placeholder images" in response.message
