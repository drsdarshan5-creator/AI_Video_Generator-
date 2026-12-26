"""Isolated Wan 2.2 TI2V-5B worker.

Run with the ``.venv-video-wan22`` interpreter. Reads one JSON payload on stdin,
writes the MP4 to ``output_path`` and prints one JSON result line on stdout.
Library output is redirected to stderr so stdout stays machine-readable.
"""
import contextlib
import gc
import importlib
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def center_crop_box(src_w: int, src_h: int, dst_w: int, dst_h: int) -> Tuple[int, int, int, int]:
    """Largest centred box of the source with the destination aspect ratio."""
    src_ratio = src_w / src_h
    dst_ratio = dst_w / dst_h
    if src_ratio > dst_ratio:
        crop_w = round(src_h * dst_ratio)
        left = (src_w - crop_w) // 2
        return left, 0, left + crop_w, src_h
    crop_h = round(src_w / dst_ratio)
    top = (src_h - crop_h) // 2
    return 0, top, src_w, top + crop_h


def fit_image(image: Any, width: int, height: int) -> Any:
    """Centre-crop and resize a PIL image to exactly ``width`` x ``height``."""
    pil_image: Any = importlib.import_module("PIL.Image")
    image = image.convert("RGB")
    box = center_crop_box(image.width, image.height, width, height)
    return image.crop(box).resize((width, height), pil_image.Resampling.LANCZOS)


def keeps_fp32(param_name: str, keep_in_fp32_modules: Iterable[str]) -> bool:
    """Whether a weight stays float32 (same matching rule diffusers uses)."""
    parts = param_name.split(".")
    return any(module in parts for module in keep_in_fp32_modules)


def transformer_shard_files(transformer_dir: Path) -> List[Path]:
    """Safetensors shards of the transformer, from the index when present."""
    index_path = transformer_dir / "diffusion_pytorch_model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        return [transformer_dir / name for name in sorted(set(weight_map.values()))]
    single = transformer_dir / "diffusion_pytorch_model.safetensors"
    if single.is_file():
        return [single]
    raise FileNotFoundError(f"No transformer weights found in {transformer_dir}")


def _apply_group_offload(transformer: Any, vae: Any, payload: Dict[str, Any], torch: Any, device: Any) -> None:
    """Leaf-level group offloading streams weights to the GPU layer by layer.

    It is attached to the modules themselves, so the text-to-video and
    image-to-video pipelines can share one offloaded transformer and VAE.
    """
    cpu = torch.device("cpu")
    transformer.enable_group_offload(
        onload_device=device, offload_device=cpu, offload_type="leaf_level",
        use_stream=bool(payload.get("group_offload_use_stream", False)),
    )
    vae.enable_group_offload(onload_device=device, offload_device=cpu, offload_type="leaf_level")


def _configure_pipeline_offload(pipe: Any, mode: str, device: Any) -> None:
    """Pipeline-level offload for the non-group modes."""
    if mode == "sequential":
        pipe.enable_sequential_cpu_offload(device=device)
    elif mode == "model":
        pipe.enable_model_cpu_offload(device=device)
    elif mode == "none":
        pipe.to(device)
    else:
        raise ValueError(f"Unsupported Wan 2.2 offload mode: {mode}")


def _resolve_model_dir(payload: Dict[str, Any]) -> Path:
    """Local directory of the diffusers model, downloading it if allowed."""
    model_path = payload.get("model_path")
    if model_path:
        if not Path(model_path).is_dir():
            raise FileNotFoundError(f"Configured Wan 2.2 model path does not exist: {model_path}")
        return Path(model_path)
    hub: Any = importlib.import_module("huggingface_hub")
    return Path(
        hub.snapshot_download(
            payload["model_id"],
            revision=payload.get("model_revision") or None,
            cache_dir=payload.get("cache_dir") or None,
            local_files_only=bool(payload.get("local_files_only")),
        )
    )


def _encode_prompts(
    payload: Dict[str, Any], torch: Any, diffusers: Any, model_dir: Path, device: Any
) -> Tuple[Any, Any]:
    """Stage 1: encode prompts with only the text encoder loaded, then free it.

    The UMT5 encoder is ~11 GB; keeping it out of memory while the transformer
    loads is what lets the model fit in 24 GB of RAM.
    """
    hooks: Any = importlib.import_module("diffusers.hooks")
    pipe = diffusers.WanPipeline.from_pretrained(
        str(model_dir), transformer=None, vae=None, torch_dtype=torch.bfloat16,
    )
    try:
        hooks.apply_group_offloading(
            pipe.text_encoder, onload_device=device, offload_device=torch.device("cpu"),
            offload_type="leaf_level",
        )
        with torch.no_grad():
            prompt_embeds, negative_embeds = pipe.encode_prompt(
                prompt=payload["prompt"],
                negative_prompt=payload.get("negative_prompt") or None,
                do_classifier_free_guidance=payload["guidance_scale"] > 1.0,
                device=device,
                dtype=torch.bfloat16,
            )
        prompt_embeds = prompt_embeds.detach().to("cpu")
        if negative_embeds is not None:
            negative_embeds = negative_embeds.detach().to("cpu")
    finally:
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    return prompt_embeds, negative_embeds


def _load_transformer_low_memory(torch: Any, diffusers: Any, model_dir: Path) -> Any:
    """Stage 2: build the transformer tensor by tensor, casting to bfloat16.

    The weights are float32 on disk (~18.6 GB). Loading a whole shard and then
    casting needs far more memory than a 24 GB machine has; streaming one
    tensor at a time keeps the peak near the final ~9.3 GB bfloat16 size.
    """
    accelerate: Any = importlib.import_module("accelerate")
    accelerate_utils: Any = importlib.import_module("accelerate.utils")
    safetensors: Any = importlib.import_module("safetensors")

    transformer_dir = model_dir / "transformer"
    model_cls = diffusers.WanTransformer3DModel
    config = model_cls.load_config(str(transformer_dir))
    with accelerate.init_empty_weights():
        model = model_cls.from_config(config)
    keep_fp32 = tuple(getattr(model, "_keep_in_fp32_modules", None) or ())

    expected = set(model.state_dict().keys())
    loaded = set()
    for shard in transformer_shard_files(transformer_dir):
        with safetensors.safe_open(str(shard), framework="pt", device="cpu") as weights:
            for name in weights.keys():
                if name not in expected:
                    continue
                dtype = torch.float32 if keeps_fp32(name, keep_fp32) else torch.bfloat16
                tensor = weights.get_tensor(name).to(dtype)
                # dtype must be explicit, or accelerate casts back to the
                # placeholder's float32.
                accelerate_utils.set_module_tensor_to_device(
                    model, name, "cpu", value=tensor, dtype=dtype
                )
                loaded.add(name)
                del tensor
        gc.collect()

    missing = expected - loaded
    if missing:
        sample = ", ".join(sorted(missing)[:5])
        raise RuntimeError(f"Wan 2.2 transformer weights are missing {len(missing)} tensors: {sample}")
    return model.eval()


class PipelineCache:
    """Transformer, VAE and pipelines kept loaded between requests (--serve)."""

    def __init__(self) -> None:
        self.key: Optional[Tuple[Any, ...]] = None
        self.transformer: Any = None
        self.vae: Any = None
        self.pipelines: Dict[bool, Any] = {}

    def clear(self, torch: Any) -> None:
        self.key = None
        self.transformer = None
        self.vae = None
        self.pipelines = {}
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def cache_key(payload: Dict[str, Any], model_dir: Path, image_mode: bool) -> Tuple[Any, ...]:
    """What forces a reload; group offload shares modules across both modes."""
    mode = str(payload.get("offload", "group")).strip().lower()
    key: Tuple[Any, ...] = (
        str(model_dir), mode,
        bool(payload.get("group_offload_use_stream", False)),
        bool(payload.get("vae_tiling", True)),
    )
    # Pipeline-level offload hooks can't be shared, so other modes keep one
    # pipeline and reload when switching between text and image input.
    return key if mode == "group" else key + (image_mode,)


def _get_pipeline(
    cache: PipelineCache, payload: Dict[str, Any], torch: Any, diffusers: Any,
    model_dir: Path, device: Any, image_mode: bool,
) -> Tuple[Any, str, bool]:
    """Pipeline for this request, loading the model only when needed.

    Returns the pipeline, the offload mode and whether the model was reused.
    """
    mode = str(payload.get("offload", "group")).strip().lower()
    key = cache_key(payload, model_dir, image_mode)
    reused = cache.key == key
    if not reused:
        cache.clear(torch)
        cache.transformer = _load_transformer_low_memory(torch, diffusers, model_dir)
        # The model card loads the VAE in float32.
        cache.vae = diffusers.AutoencoderKLWan.from_pretrained(
            str(model_dir), subfolder="vae", torch_dtype=torch.float32
        )
        if payload.get("vae_tiling", True) and hasattr(cache.vae, "enable_tiling"):
            try:
                cache.vae.enable_tiling()
            except (NotImplementedError, ValueError, AttributeError):
                pass
        if mode == "group":
            _apply_group_offload(cache.transformer, cache.vae, payload, torch, device)
        cache.key = key

    pipe = cache.pipelines.get(image_mode)
    if pipe is None:
        pipeline_cls = diffusers.WanImageToVideoPipeline if image_mode else diffusers.WanPipeline
        pipe = pipeline_cls.from_pretrained(
            str(model_dir),
            transformer=cache.transformer,
            vae=cache.vae,
            text_encoder=None,
            tokenizer=None,
            torch_dtype=torch.bfloat16,
        )
        if mode != "group":
            _configure_pipeline_offload(pipe, mode, device)
        cache.pipelines[image_mode] = pipe
    return pipe, mode, reused


def _generate(payload: Dict[str, Any], cache: PipelineCache) -> Dict[str, Any]:
    torch: Any = importlib.import_module("torch")
    diffusers: Any = importlib.import_module("diffusers")
    export_to_video: Any = importlib.import_module("diffusers.utils").export_to_video
    imageio: Any = importlib.import_module("imageio.v2")

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA is unavailable; CPU-only Wan 2.2 inference is disabled.")
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)

    width, height, frames = payload["width"], payload["height"], payload["frames"]
    image = None
    if payload.get("image_path"):
        pil_image: Any = importlib.import_module("PIL.Image")
        with pil_image.open(payload["image_path"]) as source_image:
            image = fit_image(source_image, width, height)

    model_dir = _resolve_model_dir(payload)
    prompt_embeds, negative_embeds = _encode_prompts(payload, torch, diffusers, model_dir, device)
    pipe, offload_used, model_reused = _get_pipeline(
        cache, payload, torch, diffusers, model_dir, device, image_mode=image is not None
    )

    call_kwargs: Dict[str, Any] = {
        "prompt_embeds": prompt_embeds.to(device),
        "negative_prompt_embeds": negative_embeds.to(device) if negative_embeds is not None else None,
        "height": height,
        "width": width,
        "num_frames": frames,
        "num_inference_steps": payload["inference_steps"],
        "guidance_scale": payload["guidance_scale"],
        "generator": torch.Generator(device="cpu").manual_seed(payload["seed"]),
    }
    if image is not None:
        call_kwargs["image"] = image

    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    try:
        result = pipe(**call_kwargs)
        torch.cuda.synchronize(device)
    finally:
        inference_time = time.perf_counter() - started
        peak_allocated = torch.cuda.max_memory_allocated(device)
        gc.collect()
        torch.cuda.empty_cache()

    video_frames = result.frames[0]
    output_path = Path(payload["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(video_frames, str(output_path), fps=payload["fps"])

    reader = imageio.get_reader(str(output_path), format="ffmpeg")
    try:
        file_frames = reader.count_frames()
        size = reader.get_meta_data().get("size")
    finally:
        reader.close()
    if file_frames < 1 or not output_path.is_file() or output_path.stat().st_size <= 0:
        raise RuntimeError("Wan 2.2 output failed MP4 validation.")

    return {
        "mode": "image_to_video" if image is not None else "text_to_video",
        "width": size[0] if size else width,
        "height": size[1] if size else height,
        "frames": file_frames,
        "fps": payload["fps"],
        "inference_time_seconds": inference_time,
        "device": str(device),
        "dtype": "bfloat16",
        "offload": offload_used,
        "model_reused": model_reused,
        "gpu": gpu_name,
        "gpu_peak_allocated_bytes": peak_allocated,
    }


def _respond(message: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def _serve() -> int:
    """Handle one JSON request per stdin line, keeping the model loaded."""
    cache = PipelineCache()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            if payload.get("command") == "shutdown":
                _respond({"ok": True, "shutdown": True})
                return 0
            with contextlib.redirect_stdout(sys.stderr):
                result = _generate(payload, cache)
            _respond({"ok": True, "result": result})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            if "OutOfMemory" in type(exc).__name__ or "out of memory" in str(exc).lower():
                # Drop the cached model so the next request starts clean.
                torch_module = sys.modules.get("torch")
                if torch_module is not None:
                    cache.clear(torch_module)
            _respond({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


def main() -> int:
    if "--serve" in sys.argv[1:]:
        return _serve()
    try:
        payload = json.load(sys.stdin)
        with contextlib.redirect_stdout(sys.stderr):
            result = _generate(payload, PipelineCache())
        _respond({"ok": True, "result": result})
        return 0
    except Exception as exc:
        _respond({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
