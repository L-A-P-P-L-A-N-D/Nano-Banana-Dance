"""Configuration, checkpoint state management, iCloud-safe image IO, and FFmpeg binary resolution."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def ensure_local_file(p: Path) -> Path:
    """Ensure macOS iCloud Drive evicted file (st_blocks == 0) is materialized locally before reading."""
    p = Path(p)
    if sys.platform == "darwin" and p.exists():
        st = p.stat()
        if getattr(st, "st_blocks", 1) == 0 and st.st_size > 0:
            subprocess.run(["brctl", "download", str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(40):
                if getattr(p.stat(), "st_blocks", 1) > 0:
                    break
                time.sleep(0.4)
    return p


def safe_imread_bgr(p: Path) -> np.ndarray:
    """Robustly read BGR image across standard disks and macOS iCloud Drive folders."""
    p = ensure_local_file(Path(p))
    for attempt in range(4):
        try:
            data = np.frombuffer(p.read_bytes(), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                return img
        except OSError:
            if sys.platform == "darwin":
                subprocess.run(["brctl", "download", str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(1.0 * (attempt + 1))
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise FileNotFoundError(f"Failed to read image: {p}")
    return img


def load_yaml(rel_or_abs_path: str) -> Dict[str, Any]:
    p = Path(rel_or_abs_path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    ensure_local_file(p)
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_or_abs_path: str) -> Path:
    p = Path(rel_or_abs_path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p


def get_ffmpeg_binaries() -> Tuple[str, str]:
    """Resolve ffmpeg and ffprobe paths (system PATH, static-ffmpeg, or imageio-ffmpeg)."""
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if ffmpeg_bin and ffprobe_bin:
        return ffmpeg_bin, ffprobe_bin

    try:
        import imageio_ffmpeg
        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        if ffmpeg_bin:
            return ffmpeg_bin, ffprobe_bin or ""
    except Exception:
        pass

    try:
        import static_ffmpeg
        static_ffmpeg.add_paths()
        ffmpeg_bin = shutil.which("ffmpeg")
        ffprobe_bin = shutil.which("ffprobe")
        if ffmpeg_bin:
            return ffmpeg_bin, ffprobe_bin or ""
    except Exception:
        pass

    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg binary not found in PATH, static_ffmpeg, or imageio_ffmpeg.")
    return ffmpeg_bin, ffprobe_bin or ""


def ensure_project_dirs(pipeline_cfg: Dict[str, Any], shots_cfg: Dict[str, Any]) -> None:
    paths = pipeline_cfg["paths"]
    for key in ["views_dir", "work_dir", "shots_work_dir"]:
        resolve_path(paths[key]).mkdir(parents=True, exist_ok=True)
    if "api_grids_dir" in paths:
        resolve_path(paths["api_grids_dir"]).mkdir(parents=True, exist_ok=True)
    resolve_path(paths["source_video"]).parent.mkdir(parents=True, exist_ok=True)
    resolve_path(paths["output_final"]).parent.mkdir(parents=True, exist_ok=True)

    shots_root = resolve_path(paths["shots_work_dir"])
    for shot in shots_cfg.get("shots", []):
        shot_dir = shots_root / shot["id"]
        for sub in [
            "orig_24fps",
            "orig_12fps",
            "grids_in",
            "grids_out",
            "gen_12fps",
            "post_12fps",
            "manual_fix",
        ]:
            (shot_dir / sub).mkdir(parents=True, exist_ok=True)


def load_state(state_path: Path) -> Dict[str, Any]:
    if state_path.exists():
        ensure_local_file(state_path)
        with open(state_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "stage0_completed": False,
        "metrics": {
            "image_gen_calls": 0,
            "image_gen_retries": 0,
            "vlm_calls": 0,
            "anchor_ssim_records": [],
            "circuit_breaker_events": [],
        },
        "shots": {},
    }


def save_state(state_path: Path, state: Dict[str, Any]) -> None:
    state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, state_path)
