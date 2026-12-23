#!/usr/bin/env python3
"""Nullpunkt render entrypoint for free cloud GPUs (Kaggle 2x T4 / Colab).

The script is intentionally self-contained: it can be uploaded to Kaggle as a
single script kernel, run in Colab, or executed locally. Model weights are only
downloaded in a real render, never during ``--dry-run``.

Examples
--------
    python render/render_scene.py --scene scenes/example_nullpunkt_001.json --dry-run
    python render/render_scene.py --scene scenes/example_nullpunkt_001.json --mode draft
    python render/render_scene.py --scene nullpunkt_001 --mode final --output-dir /kaggle/working/outputs

Exit codes
----------
    0  success (real render or dry-run)
    1  scene invalid
    2  usage / environment / runtime error
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import struct
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "scenes" / "schema" / "scene.schema.json"
SCENE_DIR = REPO_ROOT / "scenes"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs"


def default_output_dir() -> Path:
    """Kaggle only persists /kaggle/working, so keep outputs there on a kernel run."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return Path("/kaggle/working/outputs")
    return DEFAULT_OUTPUT_DIR

EXIT_OK = 0
EXIT_INVALID = 1
EXIT_ERROR = 2

#: Target hardware for this pipeline: one free Kaggle NVIDIA T4 with 16 GB VRAM.
TARGET_VRAM_GB = 16.0
#: Below this the runner switches to the most aggressive memory saving profile.
LOW_VRAM_GB = 16.5

#: Mode presets. Applied when the requested mode differs from the mode stored
#: in the scene file, so a "final" scene can be previewed cheaply as a draft.
MODE_PRESETS: dict[str, dict[str, Any]] = {
    # diffusers requires width and height to be multiples of 32 (VAE 8x + patch 2x).
    "draft": {"width": 832, "height": 480, "steps": 12, "num_frames": 97},
    "final": {"width": 1280, "height": 704, "steps": 30, "num_frames": 121},
}

#: Model fallbacks, in order. Overridable per scene or via --model.
MODEL_FALLBACKS: tuple[str, ...] = (
    "Lightricks/LTX-Video",
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
)

MAX_STEPS = 80
MAX_WIDTH = 1920
MAX_HEIGHT = 1088
MAX_FRAMES = 257


#: Job payload injected by kaggle/push_job.sh at push time so a single-file
#: Kaggle kernel knows which scene to render. Always ``None`` in the repository.
INLINE_JOB: dict[str, Any] | None = None


class RenderError(RuntimeError):
    """Fatal, user-facing error (message is safe to print)."""


class SceneInvalid(RenderError):
    """The scene file does not satisfy the scene schema."""


# --------------------------------------------------------------------------- #
# Embedded copy of scenes/schema/scene.schema.json.
# It keeps render_scene.py usable as a single-file Kaggle kernel, where the
# repository layout is not available. `scripts/ci_checks.py` asserts that this
# copy and the JSON file never drift apart.
# --------------------------------------------------------------------------- #
_FALLBACK_SCHEMA_JSON = r"""{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://github.com/niknight1403/Nullpunkt/scenes/schema/scene.schema.json",
  "title": "Nullpunkt Scene",
  "description": "Single render scene for the Nullpunkt film pipeline (draft/final pass on free cloud GPUs).",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "id",
    "title",
    "prompt",
    "camera",
    "render",
    "output"
  ],
  "properties": {
    "id": {
      "type": "string",
      "pattern": "^[a-z0-9][a-z0-9_-]{2,63}$",
      "description": "Stable scene id. Used for outputs/<id>.mp4 and outputs/<id>_meta.json."
    },
    "title": {
      "type": "string",
      "minLength": 1,
      "maxLength": 120
    },
    "prompt": {
      "type": "string",
      "minLength": 10,
      "maxLength": 2000,
      "description": "Positive prompt for the text-to-video model."
    },
    "negative_prompt": {
      "type": "string",
      "maxLength": 2000,
      "default": ""
    },
    "camera": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "movement",
        "focal_length",
        "duration_sec",
        "fps"
      ],
      "properties": {
        "movement": {
          "type": "string",
          "enum": [
            "static",
            "pan_left",
            "pan_right",
            "tilt_up",
            "tilt_down",
            "dolly_in",
            "dolly_out",
            "orbit_left",
            "orbit_right",
            "crane_up",
            "crane_down",
            "handheld"
          ]
        },
        "focal_length": {
          "type": "number",
          "minimum": 8,
          "maximum": 300,
          "description": "Virtual focal length in mm (18 = wide, 50 = normal, 85 = portrait)."
        },
        "duration_sec": {
          "type": "number",
          "minimum": 1,
          "maximum": 30
        },
        "fps": {
          "type": "integer",
          "enum": [
            8,
            12,
            16,
            24,
            25,
            30
          ]
        }
      }
    },
    "render": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "mode",
        "width",
        "height",
        "steps",
        "seed",
        "model"
      ],
      "properties": {
        "mode": {
          "type": "string",
          "enum": [
            "draft",
            "final"
          ]
        },
        "width": {
          "type": "integer",
          "minimum": 256,
          "maximum": 1920,
          "multipleOf": 32,
          "description": "Frame width in pixels. Must be a multiple of 32 (latent video models)."
        },
        "height": {
          "type": "integer",
          "minimum": 256,
          "maximum": 1088,
          "multipleOf": 32,
          "description": "Frame height in pixels. Must be a multiple of 32 (latent video models)."
        },
        "steps": {
          "type": "integer",
          "minimum": 4,
          "maximum": 80
        },
        "seed": {
          "type": "integer",
          "minimum": 0,
          "maximum": 4294967295
        },
        "model": {
          "type": "string",
          "minLength": 3,
          "maxLength": 200,
          "description": "Hugging Face model id, e.g. Lightricks/LTX-Video or Wan-AI/Wan2.1-T2V-1.3B-Diffusers."
        },
        "guidance_scale": {
          "type": "number",
          "minimum": 0,
          "maximum": 20,
          "default": 3.0
        },
        "num_frames": {
          "type": "integer",
          "minimum": 8,
          "maximum": 257
        }
      }
    },
    "output": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "filename",
        "upload_target"
      ],
      "properties": {
        "filename": {
          "type": "string",
          "pattern": "^[A-Za-z0-9._-]+\\.mp4$"
        },
        "upload_target": {
          "type": "string",
          "enum": [
            "none",
            "huggingface",
            "github_release",
            "kaggle_dataset"
          ]
        }
      }
    }
  }
}"""


def _embedded_schema() -> dict[str, Any]:
    return json.loads(_FALLBACK_SCHEMA_JSON)


# --------------------------------------------------------------------------- #
# Logging helpers
# --------------------------------------------------------------------------- #
def log(message: str) -> None:
    """Progress output goes to stderr; stdout stays reserved for machine output."""
    stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[nullpunkt {stamp}] {message}", file=sys.stderr, flush=True)


def warn(message: str) -> None:
    log(f"WARNING: {message}")


def fail(message: str, code: int = EXIT_ERROR) -> "NoReturn":  # type: ignore[name-defined]
    print(f"[nullpunkt] ERROR: {message}", file=sys.stderr, flush=True)
    raise SystemExit(code)


# --------------------------------------------------------------------------- #
# Scene loading / validation
# --------------------------------------------------------------------------- #
def resolve_scene_path(raw: str) -> Path:
    """Accept a file path, a bare id (nullpunkt_001) or a repo-relative path."""
    candidate = Path(raw).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    if not candidate.is_absolute():
        for base in (Path.cwd(), REPO_ROOT, SCENE_DIR):
            probe = base / raw
            if probe.is_file():
                return probe.resolve()
        probe = SCENE_DIR / f"{Path(raw).stem}.json"
        if probe.is_file():
            return probe.resolve()
        # last resort: match the scene id inside the JSON files
        wanted = Path(raw).stem
        for scene_file in sorted(SCENE_DIR.glob("*.json")):
            try:
                if json.loads(scene_file.read_text(encoding="utf-8")).get("id") == wanted:
                    return scene_file.resolve()
            except (OSError, ValueError):
                continue
    raise RenderError(
        f"scene not found: {raw}\n"
        f"  looked in: {Path.cwd()}, {REPO_ROOT}, {SCENE_DIR}\n"
        "  pass a path like scenes/example_nullpunkt_001.json or a scene id like nullpunkt_001"
    )


def load_scene(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            scene = json.load(handle)
    except json.JSONDecodeError as exc:
        raise SceneInvalid(f"{path} is not valid JSON (line {exc.lineno}, column {exc.colno}: {exc.msg})") from exc
    except OSError as exc:
        raise SceneInvalid(f"cannot read {path}: {exc}") from exc
    if not isinstance(scene, dict):
        raise SceneInvalid(f"{path}: scene must be a JSON object, got {type(scene).__name__}")
    return scene


def load_schema() -> dict[str, Any]:
    if SCHEMA_PATH.is_file():
        try:
            with SCHEMA_PATH.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            warn(f"could not read {SCHEMA_PATH} ({exc}); using embedded schema copy")
    else:
        log("schema file not found next to the script; using embedded schema copy")
    return _embedded_schema()


def _fallback_errors(scene: dict[str, Any]) -> list[str]:
    """Minimal structural check used when jsonschema is not installed."""
    schema = _embedded_schema()
    errors: list[str] = []
    for field in schema.get("required", []):
        if field not in scene:
            errors.append(f"missing required field '{field}'")
    camera = scene.get("camera") or {}
    if isinstance(camera, dict):
        for field in ("movement", "focal_length", "duration_sec", "fps"):
            if field not in camera:
                errors.append(f"camera: missing required field '{field}'")
    render = scene.get("render") or {}
    if isinstance(render, dict):
        for field in ("mode", "width", "height", "steps", "seed", "model"):
            if field not in render:
                errors.append(f"render: missing required field '{field}'")
        if render.get("mode") not in ("draft", "final"):
            errors.append("render.mode must be 'draft' or 'final'")
    output = scene.get("output") or {}
    if isinstance(output, dict):
        for field in ("filename", "upload_target"):
            if field not in output:
                errors.append(f"output: missing required field '{field}'")
    return errors


def validate_scene(scene: dict[str, Any], label: str) -> None:
    schema = load_schema()
    try:
        import jsonschema
    except ModuleNotFoundError:
        errors = _fallback_errors(scene)
        if errors:
            raise SceneInvalid(f"{label} failed validation: " + "; ".join(errors))
        warn("jsonschema not installed, used built-in structural check only")
        return

    validator = jsonschema.Draft202012Validator(schema)
    problems = []
    for error in sorted(validator.iter_errors(scene), key=lambda err: list(err.absolute_path)):
        location = "/".join(str(part) for part in error.absolute_path) or "<root>"
        problems.append(f"{location}: {error.message}")
    if problems:
        raise SceneInvalid(f"{label} failed schema validation:\n  - " + "\n  - ".join(problems))


# --------------------------------------------------------------------------- #
# Render plan
# --------------------------------------------------------------------------- #
# Latent video models need both sides on a 32 pixel grid.
PIXEL_STEP = 32


def _round_to(value: float, step: int = PIXEL_STEP) -> int:
    return max(step, int(round(value / step)) * step)


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def build_plan(scene: dict[str, Any], mode: str | None, model_override: str | None,
               seed_override: int | None) -> dict[str, Any]:
    """Merge scene values, mode preset and CLI overrides into a render plan."""
    render = dict(scene.get("render") or {})
    camera = dict(scene.get("camera") or {})
    scene_mode = render.get("mode", "draft")
    effective_mode = mode or scene_mode
    if effective_mode not in MODE_PRESETS:
        raise RenderError(f"unknown mode '{effective_mode}' (expected 'draft' or 'final')")

    width = int(render.get("width") or MODE_PRESETS[effective_mode]["width"])
    height = int(render.get("height") or MODE_PRESETS[effective_mode]["height"])
    steps = int(render.get("steps") or MODE_PRESETS[effective_mode]["steps"])
    num_frames = render.get("num_frames")

    if effective_mode != scene_mode:
        preset = MODE_PRESETS[effective_mode]
        width = preset["width"]
        height = preset["height"]
        steps = preset["steps"]
        num_frames = preset["num_frames"]
        log(f"mode override: scene is '{scene_mode}', rendering as '{effective_mode}' "
            f"with the {effective_mode} preset ({width}x{height}, {steps} steps)")

    fps = int(camera.get("fps") or 24)
    duration = float(camera.get("duration_sec") or 5)
    if num_frames is None:
        # +1 because a clip of N frames at fps covers (N-1)/fps seconds.
        num_frames = int(round(duration * fps)) + 1
    num_frames = _clamp(int(num_frames), 8, MAX_FRAMES)

    snapped_width = _clamp(_round_to(width, PIXEL_STEP), 256, MAX_WIDTH)
    snapped_height = _clamp(_round_to(height, PIXEL_STEP), 256, MAX_HEIGHT)
    if (snapped_width, snapped_height) != (width, height):
        log(f"resolution snapped to the 32px grid: {width}x{height} -> "
            f"{snapped_width}x{snapped_height}")

    plan = {
        "id": str(scene["id"]),
        "title": str(scene.get("title", scene["id"])),
        "prompt": str(scene["prompt"]),
        "negative_prompt": str(scene.get("negative_prompt") or ""),
        "mode": effective_mode,
        "scene_mode": scene_mode,
        "model": model_override or str(render.get("model") or MODEL_FALLBACKS[0]),
        "width": snapped_width,
        "height": snapped_height,
        "steps": _clamp(steps, 4, MAX_STEPS),
        "num_frames": num_frames,
        "fps": fps,
        "duration_sec": round(num_frames / max(fps, 1), 3),
        "seed": int(seed_override if seed_override is not None else render.get("seed", 0)),
        "guidance_scale": float(render.get("guidance_scale", 3.0)),
        "camera_movement": str(camera.get("movement", "static")),
        "focal_length": float(camera.get("focal_length", 35)),
        "filename": str((scene.get("output") or {}).get("filename") or f"{scene['id']}.mp4"),
        "upload_target": str((scene.get("output") or {}).get("upload_target") or "none"),
    }
    return plan


# --------------------------------------------------------------------------- #
# GPU / environment inspection (never raises, safe without torch)
# --------------------------------------------------------------------------- #
def gpu_report() -> dict[str, Any]:
    report: dict[str, Any] = {
        "cuda_available": False,
        "device_name": None,
        "total_vram_gb": None,
        "free_vram_gb": None,
        "device_count": 0,
        "torch_version": None,
        "cuda_version": None,
        "note": None,
    }
    try:
        import torch
    except ModuleNotFoundError:
        report["note"] = "torch not installed (dry-run only environment)"
        return report

    report["torch_version"] = getattr(torch, "__version__", None)
    report["cuda_version"] = getattr(getattr(torch, "version", None), "cuda", None)
    try:
        report["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as exc:  # pragma: no cover - broken driver
        report["note"] = f"torch.cuda.is_available() raised: {exc}"
        return report
    if not report["cuda_available"]:
        report["note"] = "no CUDA device visible"
        return report
    try:
        report["device_count"] = int(torch.cuda.device_count())
        index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        total = getattr(props, "total_memory", 0) / (1024 ** 3)
        free, _ = torch.cuda.mem_get_info(index)
        report["device_name"] = torch.cuda.get_device_name(index)
        report["total_vram_gb"] = round(float(total), 2)
        report["free_vram_gb"] = round(float(free) / (1024 ** 3), 2)
    except Exception as exc:  # pragma: no cover - driver edge cases
        report["note"] = f"could not read device properties: {exc}"
    return report


def memory_profile(report: dict[str, Any], force_offload: bool) -> dict[str, Any]:
    """Pick dtype and memory savers for the 16 GB T4 target."""
    vram = report.get("total_vram_gb") or 0.0
    device = (report.get("device_name") or "").lower()
    supports_bf16 = "a100" in device or "h100" in device or "l4" in device or "b200" in device
    low_vram = force_offload or vram == 0 or vram < LOW_VRAM_GB
    return {
        "dtype": "bfloat16" if supports_bf16 else "float16",
        "cpu_offload": low_vram,
        "vae_slicing": True,
        "vae_tiling": low_vram,
        "attention_slicing": low_vram,
        "profile": "t4-16gb" if low_vram else "high-vram",
    }


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def _import_diffusers():
    try:
        import diffusers  # noqa: F401
    except ModuleNotFoundError as exc:
        raise RenderError(
            "diffusers is not installed. Install the render dependencies first:\n"
            "    pip install -r render/requirements.txt"
        ) from exc
    return diffusers


def build_pipeline(plan: dict[str, Any], profile: dict[str, Any]):
    """Load the text-to-video pipeline with a clean fallback chain."""
    import torch
    diffusers = _import_diffusers()

    dtype = torch.bfloat16 if profile["dtype"] == "bfloat16" else torch.float16
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    if not token:
        log("HF_TOKEN not set; using anonymous Hugging Face downloads (rate limited)")

    candidates = [plan["model"]] + [m for m in MODEL_FALLBACKS if m != plan["model"]]
    errors: list[str] = []
    for model_id in candidates:
        try:
            log(f"loading pipeline for {model_id} (dtype={profile['dtype']})")
            pipeline_cls = None
            if "ltx" in model_id.lower():
                pipeline_cls = getattr(diffusers, "LTXPipeline", None)
            elif "wan" in model_id.lower():
                pipeline_cls = getattr(diffusers, "WanPipeline", None)
            if pipeline_cls is None:
                # Last resort: let diffusers pick the right diffusion pipeline.
                from diffusers import DiffusionPipeline

                pipeline = DiffusionPipeline.from_pretrained(
                    model_id, torch_dtype=dtype, token=token, safety_checker=None
                )
            else:
                pipeline = pipeline_cls.from_pretrained(model_id, torch_dtype=dtype, token=token)

            if profile["cpu_offload"] and hasattr(pipeline, "enable_model_cpu_offload"):
                log("VRAM management: enable_model_cpu_offload() for 16 GB T4")
                pipeline.enable_model_cpu_offload()
            else:
                pipeline = pipeline.to("cuda")
            if profile["vae_slicing"] and hasattr(pipeline, "enable_vae_slicing"):
                pipeline.enable_vae_slicing()
            if profile["vae_tiling"] and hasattr(pipeline, "enable_vae_tiling"):
                pipeline.enable_vae_tiling()
            if profile["attention_slicing"] and hasattr(pipeline, "enable_attention_slicing"):
                pipeline.enable_attention_slicing("max")
            return pipeline, model_id
        except Exception as exc:  # noqa: BLE001 - deliberate fallback chain
            errors.append(f"{model_id}: {type(exc).__name__}: {exc}")
            warn(f"pipeline {model_id} failed: {type(exc).__name__}: {exc}")
            continue

    raise RenderError(
        "no pipeline could be loaded. Tried:\n  - " + "\n  - ".join(errors) +
        "\nCheck the model id, HF_TOKEN and that diffusers supports the model."
    )


def generate_frames(pipeline, plan: dict[str, Any]):
    """Run the text-to-video model and return a list of uint8 RGB frames."""
    import torch

    generator = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu")
    generator.manual_seed(plan["seed"])

    kwargs: dict[str, Any] = {
        "prompt": plan["prompt"],
        "num_frames": plan["num_frames"],
        "width": plan["width"],
        "height": plan["height"],
        "num_inference_steps": plan["steps"],
        "guidance_scale": plan["guidance_scale"],
        "generator": generator,
    }
    if plan["negative_prompt"]:
        kwargs["negative_prompt"] = plan["negative_prompt"]

    with torch.inference_mode():
        result = pipeline(**kwargs)

    frames = getattr(result, "frames", None)
    if frames is None:
        frames = getattr(result, "videos", None)
    if frames is None or len(frames) == 0:
        raise RenderError("pipeline returned no frames")
    clip = frames[0]
    try:
        import numpy as np

        array = np.asarray(clip)
        if array.dtype != np.uint8:
            array = (np.clip(array, 0.0, 1.0) * 255.0).round().astype("uint8")
        return list(array)
    except ImportError:  # pragma: no cover
        return list(clip)


def write_video(frames: list[Any], path: Path, fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio
    except ModuleNotFoundError as exc:
        raise RenderError(
            "imageio is not installed, cannot encode video. Install it with:\n"
            "    pip install 'imageio[ffmpeg]'"
        ) from exc
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=8,
                            macro_block_size=8) as writer:
        for frame in frames:
            writer.append_data(frame)


def write_dummy_video(path: Path, width: int, height: int, fps: int) -> None:
    """Create a tiny placeholder clip so --dry-run produces a real artifact.

    Uses ffmpeg through imageio when available; otherwise writes a minimal
    ISO-BMFF container stub. No model weights and no GPU are involved.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import numpy as np
        import imageio.v2 as imageio

        frame = np.zeros((height, width, 3), dtype="uint8")
        frame[:, :, 2] = 96  # dim blue slate
        with imageio.get_writer(path, fps=fps, codec="libx264", quality=6,
                                macro_block_size=8) as writer:
            for _ in range(max(2, min(fps, 12))):
                writer.append_data(frame)
        return
    except Exception as exc:  # noqa: BLE001 - stub fallback is intentional
        log(f"placeholder encoder unavailable ({type(exc).__name__}); writing container stub")

    ftyp = struct.pack(">I4s4sI4s", 24, b"ftyp", b"isom", 0x200, b"isomiso2")
    free = struct.pack(">I4s", 8, b"free")
    path.write_bytes(ftyp + free)


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_meta(meta_path: Path, meta: dict[str, Any]) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def peak_vram_gb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    except Exception:  # noqa: BLE001 - telemetry must never break a render
        return None
    return None


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="render_scene.py",
        description="Render one Nullpunkt scene on a free cloud GPU (Kaggle 2x T4 / Colab).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--scene", required=True,
                        help="Path to a scene JSON file or a scene id such as nullpunkt_001.")
    parser.add_argument("--mode", choices=sorted(MODE_PRESETS), default=None,
                        help="Override the scene mode (draft = 480p few steps, final = higher res).")
    parser.add_argument("--output-dir", default=None,
                        help="Directory for <id>.mp4 and <id>_meta.json "
                             f"(default: {DEFAULT_OUTPUT_DIR}, or /kaggle/working/outputs on Kaggle).")
    parser.add_argument("--model", default=None, help="Override the Hugging Face model id.")
    parser.add_argument("--seed", type=int, default=None, help="Override the scene seed.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate everything, inspect the GPU and write a placeholder clip "
                             "without downloading model weights.")
    parser.add_argument("--force-cpu-offload", action="store_true",
                        help="Force enable_model_cpu_offload() even on larger GPUs.")
    parser.add_argument("--json-plan", action="store_true",
                        help="Print the resolved render plan as JSON and exit (implies --dry-run).")
    return parser


def materialise_inline_job(job: dict[str, Any]) -> Path:
    """Write the injected scene payload to disk so normal validation applies."""
    scene = job.get("scene")
    if not isinstance(scene, dict) or "id" not in scene:
        raise RenderError("INLINE_JOB is set but contains no usable scene object")
    target_dir = Path(job.get("scene_dir") or os.environ.get("TMPDIR") or "/tmp")
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{scene['id']}.json"
    target.write_text(json.dumps(scene, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def main(argv: Sequence[str] | None = None) -> int:
    argv_list = list(argv) if argv is not None else sys.argv[1:]
    if not argv_list and INLINE_JOB:
        scene_file = materialise_inline_job(INLINE_JOB)
        argv_list = ["--scene", str(scene_file)] + [str(item) for item in (INLINE_JOB.get("args") or [])]
        log(f"inline job payload: {scene_file} (args: {' '.join(argv_list[2:]) or 'none'})")
    args = build_parser().parse_args(argv_list)
    started = time.time()
    dry_run = bool(args.dry_run or args.json_plan)

    try:
        scene_path = resolve_scene_path(args.scene)
        scene = load_scene(scene_path)
        validate_scene(scene, scene_path.name)
        plan = build_plan(scene, args.mode, args.model, args.seed)
    except SceneInvalid as exc:
        fail(str(exc), EXIT_INVALID)
    except RenderError as exc:
        fail(str(exc), EXIT_ERROR)

    output_dir = Path(args.output_dir).expanduser() if args.output_dir else default_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / f"{plan['id']}.mp4"
    meta_path = output_dir / f"{plan['id']}_meta.json"

    report = gpu_report()
    profile = memory_profile(report, args.force_cpu_offload)

    if args.json_plan:
        print(json.dumps({"plan": plan, "gpu": report, "memory_profile": profile,
                          "scene_file": str(scene_path)}, indent=2, ensure_ascii=False))
        return EXIT_OK

    log(f"scene={plan['id']} mode={plan['mode']} model={plan['model']} "
        f"{plan['width']}x{plan['height']} frames={plan['num_frames']} steps={plan['steps']} "
        f"seed={plan['seed']}")
    if report["cuda_available"]:
        log(f"GPU: {report['device_name']} ({report['total_vram_gb']} GB, "
            f"{report['free_vram_gb']} GB free) -> profile {profile['profile']}, dtype {profile['dtype']}")
    else:
        warn(f"no usable CUDA GPU detected ({report.get('note') or 'unknown reason'})"
             + (" - fine for --dry-run" if dry_run else " - a real render will fail"))

    if dry_run:
        write_dummy_video(video_path, plan["width"], plan["height"], plan["fps"])
        log(f"dry-run placeholder written: {video_path}")
        render_seconds = round(time.time() - started, 3)
        peak = None
    else:
        if not report["cuda_available"]:
            fail("a real render needs a CUDA GPU. Use --dry-run locally, or run on Kaggle/Colab.", EXIT_ERROR)
        try:
            import torch

            torch.cuda.reset_peak_memory_stats()
        except Exception:  # noqa: BLE001
            pass
        pipeline, used_model = build_pipeline(plan, profile)
        if used_model != plan["model"]:
            log(f"fallback model in use: {used_model}")
            plan["model"] = used_model
        render_started = time.time()
        frames = generate_frames(pipeline, plan)
        write_video(frames, video_path, plan["fps"])
        render_seconds = round(time.time() - render_started, 3)
        peak = peak_vram_gb()
        del pipeline
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        log(f"render finished in {render_seconds}s -> {video_path}")

    meta = {
        "id": plan["id"],
        "title": plan["title"],
        "scene_file": str(scene_path),
        "scene_sha256": file_sha256(scene_path),
        "mode": plan["mode"],
        "scene_mode": plan["scene_mode"],
        "model": plan["model"],
        "width": plan["width"],
        "height": plan["height"],
        "fps": plan["fps"],
        "num_frames": plan["num_frames"],
        "duration_sec": plan["duration_sec"],
        "steps": plan["steps"],
        "guidance_scale": plan["guidance_scale"],
        "seed": plan["seed"],
        "camera": {"movement": plan["camera_movement"], "focal_length": plan["focal_length"]},
        "prompt_sha256": hashlib.sha256(plan["prompt"].encode("utf-8")).hexdigest(),
        "memory_profile": profile,
        "gpu": report,
        "vram_peak_gb": peak,
        "render_seconds": render_seconds,
        "total_seconds": round(time.time() - started, 3),
        "dry_run": dry_run,
        "output_file": str(video_path),
        "output_sha256": file_sha256(video_path),
        "upload_target": plan["upload_target"],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "hostname": platform.node(),
            "kaggle": bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")),
            "colab": bool(os.environ.get("COLAB_RELEASE_TAG")),
        },
    }
    write_meta(meta_path, meta)
    log(f"metadata written: {meta_path}")
    print(json.dumps({"status": "ok", "video": str(video_path), "meta": str(meta_path),
                      "dry_run": dry_run, "render_seconds": render_seconds}, ensure_ascii=False))
    return EXIT_OK


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except KeyboardInterrupt:
        print("[nullpunkt] interrupted", file=sys.stderr)
        sys.exit(130)
    except Exception:  # noqa: BLE001 - last resort, keep CI logs readable
        traceback.print_exc()
        print("[nullpunkt] ERROR: unexpected failure, see traceback above", file=sys.stderr)
        sys.exit(EXIT_ERROR)
