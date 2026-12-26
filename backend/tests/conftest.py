import os

# Tests assert the safe default providers. Pin them so a developer's
# backend/.env (e.g. STORY_ANALYZER_PROVIDER=local_llm, VIDEO_PROVIDER=wan22)
# does not change test behaviour; environment variables override .env values.
for _name, _value in {
    "STORY_ANALYZER_PROVIDER": "rule_based",
    "IMAGE_PROVIDER": "placeholder",
    "VOICE_PROVIDER": "placeholder",
    "VIDEO_PROVIDER": "placeholder",
    "AUDIO_PROVIDER": "placeholder",
}.items():
    os.environ[_name] = _value

import pytest  # noqa: E402

from app.database import engine  # noqa: E402


@pytest.fixture(autouse=True)
async def dispose_database_connections(anyio_backend):
    yield
    await engine.dispose()
