"""Opt-in real-GPU smoke test for the Wan 2.2 provider.

Requires the isolated .venv-video-wan22 runtime, an NVIDIA GPU and the model
(downloaded on first run unless WAN22_MODEL_PATH points to a local copy).
Run with CINEAI_WAN22_SMOKE=1; it is skipped otherwise.
"""
import os
import time

import pytest

from app.config import settings
from app.services.video_providers import VideoGenerationRequest, Wan22VideoProvider

pytestmark = pytest.mark.skipif(
    os.environ.get("CINEAI_WAN22_SMOKE") != "1",
    reason="Set CINEAI_WAN22_SMOKE=1 to run the real Wan 2.2 GPU smoke test.",
)


async def _clip(provider, prompt, seed):
    started = time.perf_counter()
    result = await provider.generate_video(
        VideoGenerationRequest(prompt=prompt, duration_seconds=1, seed=seed)
    )
    elapsed = time.perf_counter() - started
    assert result.status == "generated"
    assert result.output_path.is_file() and result.output_path.stat().st_size > 0
    assert result.metadata["frames"] == 25
    print()
    print(
        f"Wan 2.2 clip (model_reused={result.metadata['model_reused']}): "
        f"{elapsed:.0f}s total, {result.inference_time_seconds:.0f}s inference, "
        f"peak VRAM {result.metadata['gpu_peak_allocated_bytes'] / 1e9:.1f} GB, "
        f"offload={result.metadata['offload']}, steps={result.metadata['inference_steps']}"
    )
    return result


@pytest.mark.anyio
async def test_wan22_generates_clips_and_reuses_warm_model(tmp_path):
    config = settings.model_copy(update={"WAN22_OUTPUT_DIR": tmp_path})
    provider = Wan22VideoProvider(config)
    assert provider.is_available(), f"Missing isolated runtime at {provider.python_path}"
    try:
        await _clip(provider, "A paper boat drifting down a rain-soaked street, cinematic, soft light.", 7)
        second = await _clip(provider, "A lighthouse beam sweeping over a stormy sea at night.", 8)
    finally:
        await Wan22VideoProvider.shutdown_warm_worker()

    if config.WAN22_KEEP_WARM_SECONDS > 0:
        assert second.metadata["model_reused"] is True
