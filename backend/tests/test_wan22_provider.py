import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.config import BASE_DIR, Settings
from app.services.video import VideoService
from app.services.video_providers import (
    ProviderExecutionError,
    VideoGenerationRequest,
    Wan22VideoProvider,
    get_video_provider,
    list_video_providers,
)
from app.services.video_providers import wan22
from app.services.video_providers.wan22 import frames_for_duration
from app.services.video_providers.wan22_worker import (
    center_crop_box,
    keeps_fp32,
    transformer_shard_files,
)


def make_settings(tmp_path, **overrides):
    values = {
        "_env_file": None,
        "WAN22_PYTHON_PATH": Path(sys.executable),
        "WAN22_OUTPUT_DIR": tmp_path / "videos",
        "MEDIA_ROOT": tmp_path,
    }
    values.update(overrides)
    return Settings(**values)


def make_request(**overrides):
    values = {"prompt": "A baker kneads dough by warm oven light.", "seed": 3}
    values.update(overrides)
    return VideoGenerationRequest(**values)


class FakeWorker:
    returncode = 0

    def __init__(self):
        self.payload = None

    async def communicate(self, input=None):
        self.payload = json.loads(input)
        Path(self.payload["output_path"]).write_bytes(b"mp4")
        result = {
            "mode": "image_to_video" if self.payload["image_path"] else "text_to_video",
            "width": self.payload["width"],
            "height": self.payload["height"],
            "frames": self.payload["frames"],
            "fps": self.payload["fps"],
            "inference_time_seconds": 120.0,
            "device": "cuda:0",
            "dtype": "bfloat16",
            "offload": self.payload["offload"],
            "gpu": "NVIDIA GeForce RTX 5050 Laptop GPU",
            "gpu_peak_allocated_bytes": 6_000_000_000,
        }
        stdout = b"library noise\n" + json.dumps({"ok": True, "result": result}).encode()
        return stdout, b""


def test_wan22_is_registered_and_accepts_images():
    assert "wan22" in list_video_providers()
    provider = get_video_provider("wan22")
    assert isinstance(provider, Wan22VideoProvider)
    assert provider.supports_image_input is True
    assert Settings(_env_file=None).VIDEO_PROVIDER == "placeholder"


def test_importing_wan22_does_not_load_ml_runtime():
    env = {**os.environ, "PYTHONPATH": str(BASE_DIR / "backend")}
    code = (
        "import sys; from app.services.video_providers import get_video_provider; "
        "get_video_provider('wan22'); "
        "import app.services.video_providers.wan22_worker; "
        "blocked={'torch','diffusers','transformers'}; "
        "assert blocked.isdisjoint(sys.modules), blocked & set(sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=BASE_DIR, env=env,
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_wan22_settings_validation():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, WAN22_WIDTH=840)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, WAN22_DEFAULT_FRAMES=80)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, WAN22_OFFLOAD="gpu")


@pytest.mark.parametrize(
    ("duration", "expected"),
    [(1, 25), (3.4, 81), (5, 121), (8, 121), (0.1, 5)],
)
def test_frames_for_duration_is_4n_plus_1_and_capped(duration, expected):
    frames = frames_for_duration(duration, 24, 121)
    assert frames == expected
    assert (frames - 1) % 4 == 0


@pytest.mark.parametrize(
    ("src", "dst", "box"),
    [
        ((1280, 720), (832, 480), (16, 0, 1264, 720)),
        ((512, 512), (832, 480), (0, 108, 512, 403)),
        ((832, 480), (832, 480), (0, 0, 832, 480)),
    ],
)
def test_center_crop_box_matches_target_aspect(src, dst, box):
    assert center_crop_box(*src, *dst) == box


@pytest.mark.anyio
async def test_text_to_video_payload_and_result(tmp_path, monkeypatch):
    worker = FakeWorker()
    monkeypatch.setattr(wan22.asyncio, "create_subprocess_exec", AsyncMock(return_value=worker))
    provider = Wan22VideoProvider(make_settings(tmp_path))

    result = await provider.generate_video(
        make_request(duration_seconds=8, metadata={"scene_number": 2})
    )

    payload = worker.payload
    assert payload["image_path"] is None
    assert (payload["width"], payload["height"], payload["frames"]) == (832, 480, 121)
    assert payload["offload"] == "group"
    assert payload["seed"] == 3
    assert result.status == "generated"
    assert result.provider == "wan22"
    assert result.model == "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    assert result.output_path.parent == (tmp_path / "videos").resolve()
    assert result.duration_seconds == pytest.approx(121 / 24)
    assert result.metadata["mode"] == "text_to_video"
    assert result.metadata["clip_shorter_than_scene"] is True
    assert result.metadata["scene_number"] == 2


@pytest.mark.anyio
async def test_storyboard_url_becomes_image_to_video(tmp_path, monkeypatch):
    image = tmp_path / "images" / "onnx_sd15_scene_1_ab12cd34.png"
    image.parent.mkdir()
    image.write_bytes(b"png")
    worker = FakeWorker()
    monkeypatch.setattr(wan22.asyncio, "create_subprocess_exec", AsyncMock(return_value=worker))
    provider = Wan22VideoProvider(make_settings(tmp_path))

    result = await provider.generate_video(make_request(image_url="/generated/images/onnx_sd15_scene_1_ab12cd34.png"))

    assert worker.payload["image_path"] == str(image.resolve())
    assert worker.payload["frames"] == 81  # default when no duration is given
    assert result.metadata["mode"] == "image_to_video"
    assert result.metadata["source_image"] == "onnx_sd15_scene_1_ab12cd34.png"


@pytest.mark.anyio
async def test_storyboard_image_can_be_disabled(tmp_path, monkeypatch):
    worker = FakeWorker()
    monkeypatch.setattr(wan22.asyncio, "create_subprocess_exec", AsyncMock(return_value=worker))
    provider = Wan22VideoProvider(make_settings(tmp_path, WAN22_USE_STORYBOARD_IMAGE=False))

    await provider.generate_video(make_request(image_url="/generated/images/missing.png"))
    assert worker.payload["image_path"] is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    "overrides",
    [
        {"image_url": "/generated/../../secret.png"},
        {"image_url": "https://example.com/a.png"},
        {"image_url": "/generated/images/missing.png"},
        {"width": 840},
        {"fps": 60},
    ],
)
async def test_invalid_requests_fail_before_worker_start(tmp_path, monkeypatch, overrides):
    spawn = AsyncMock()
    monkeypatch.setattr(wan22.asyncio, "create_subprocess_exec", spawn)
    provider = Wan22VideoProvider(make_settings(tmp_path))

    with pytest.raises(ValueError):
        await provider.generate_video(make_request(**overrides))
    spawn.assert_not_called()


@pytest.mark.anyio
async def test_missing_runtime_is_unavailable(tmp_path):
    provider = Wan22VideoProvider(make_settings(tmp_path, WAN22_PYTHON_PATH=tmp_path / "nope.exe"))
    assert not provider.is_available()
    with pytest.raises(ProviderExecutionError, match="isolated Wan 2.2 environment"):
        await provider.generate_video(make_request())


@pytest.mark.anyio
async def test_worker_failure_is_reported_and_output_removed(tmp_path, monkeypatch):
    class FailedWorker:
        returncode = 1

        async def communicate(self, input=None):
            Path(json.loads(input)["output_path"]).write_bytes(b"partial")
            error = {"ok": False, "error": "OutOfMemoryError: CUDA out of memory"}
            return json.dumps(error).encode(), b"traceback"

    monkeypatch.setattr(
        wan22.asyncio, "create_subprocess_exec", AsyncMock(return_value=FailedWorker())
    )
    provider = Wan22VideoProvider(make_settings(tmp_path))

    result = await VideoService(video_provider=provider).generate_scene_video(make_request())
    assert result.status == "failed"
    assert "CUDA out of memory" in result.error
    assert list((tmp_path / "videos").iterdir()) == []


@pytest.mark.anyio
async def test_placeholder_storyboard_cards_fall_back_to_text_to_video(tmp_path, monkeypatch):
    card = tmp_path / "images" / "scene_2_a1b2c3.png"
    card.parent.mkdir()
    card.write_bytes(b"png")
    worker = FakeWorker()
    monkeypatch.setattr(wan22.asyncio, "create_subprocess_exec", AsyncMock(return_value=worker))
    provider = Wan22VideoProvider(make_settings(tmp_path))

    result = await provider.generate_video(make_request(image_url="/generated/images/scene_2_a1b2c3.png"))

    assert worker.payload["image_path"] is None
    assert result.metadata["mode"] == "text_to_video"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("blocks.0.norm2.weight", True),
        ("condition_embedder.time_embedder.linear_1.weight", True),
        ("scale_shift_table", True),
        ("blocks.0.attn1.to_q.weight", False),
        ("blocks.0.norm2_extra.weight", False),
    ],
)
def test_keeps_fp32_matches_whole_module_names(name, expected):
    keep = ("time_embedder", "scale_shift_table", "norm1", "norm2", "norm3")
    assert keeps_fp32(name, keep) is expected


def test_transformer_shard_files_reads_index(tmp_path):
    (tmp_path / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "part-2.safetensors", "b": "part-1.safetensors", "c": "part-1.safetensors"}})
    )
    assert transformer_shard_files(tmp_path) == [tmp_path / "part-1.safetensors", tmp_path / "part-2.safetensors"]


def test_transformer_shard_files_single_file_and_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        transformer_shard_files(tmp_path)
    single = tmp_path / "diffusion_pytorch_model.safetensors"
    single.write_bytes(b"")
    assert transformer_shard_files(tmp_path) == [single]
