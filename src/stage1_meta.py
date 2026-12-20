"""Stage 1: VLM layout metadata extraction and persistence (meta.json per shot)."""

import base64
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from .prompts import STAGE1_VLM_SYSTEM_PROMPT
from .utils import ensure_local_file, load_state, load_yaml, resolve_path, save_state


REQUIRED_META_KEYS = [
    "frame_idx",
    "camera_angle",
    "character_scale",
    "pose_and_prop",
    "fog_and_lighting",
    "has_overlay_text",
]


def validate_shot_meta(meta_list: List[Dict[str, Any]], expected_count: int) -> List[Dict[str, Any]]:
    """Validate and normalize frame-by-frame metadata list for a shot."""
    by_idx = {int(item["frame_idx"]): dict(item) for item in meta_list if "frame_idx" in item}
    normalized: List[Dict[str, Any]] = []
    for idx in range(expected_count):
        item = by_idx.get(idx, {})
        norm = {
            "frame_idx": idx,
            "camera_angle": str(item.get("camera_angle", "rear_3/4_left")),
            "character_scale": str(item.get("character_scale", "medium")),
            "pose_and_prop": str(item.get("pose_and_prop", "Match original character pose and staff orientation")),
            "fog_and_lighting": str(item.get("fog_and_lighting", "Match original ambient light and cloud mist")),
            "has_overlay_text": bool(item.get("has_overlay_text", item.get("text_regions", False))),
            "text_regions": item.get("text_regions", "overlay_text" if item.get("has_overlay_text") else "none"),
        }
        if "ref_view" in item:
            norm["ref_view"] = item["ref_view"]
        if "expression_and_gaze" in item:
            norm["expression_and_gaze"] = item["expression_and_gaze"]
        normalized.append(norm)
    return normalized


def save_shot_meta(
    shot_id: str,
    meta_list: List[Dict[str, Any]],
    pipeline_cfg_path: str = "config/pipeline.yaml",
    increment_vlm_calls: int = 1,
) -> Path:
    pipeline_cfg = load_yaml(pipeline_cfg_path)
    shots_root = resolve_path(pipeline_cfg["paths"]["shots_work_dir"])
    shot_dir = shots_root / shot_id
    orig_12 = sorted((shot_dir / "orig_12fps").glob("frame_*.png"))
    validated = validate_shot_meta(meta_list, len(orig_12))

    meta_path = shot_dir / "meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(validated, f, ensure_ascii=False, indent=2)

    state_path = resolve_path(pipeline_cfg["paths"]["state_file"])
    state = load_state(state_path)
    state["metrics"]["vlm_calls"] = int(state["metrics"].get("vlm_calls", 0)) + increment_vlm_calls
    s_entry = state["shots"].setdefault(shot_id, {})
    s_entry["meta_completed"] = True
    s_entry["meta_frame_count"] = len(validated)
    save_state(state_path, state)
    return meta_path


def call_gemini_rest_stage1(frame_paths: List[Path], api_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Call Official Gemini VLM to extract per-frame layout metadata using header-based authentication."""
    from .api_clients import load_gemini_api_key

    g_cfg = api_cfg["gemini_rest"]
    api_key = load_gemini_api_key(
        env_name=g_cfg.get("api_key_env", "GEMINI_API_KEY"),
        keychain_service=g_cfg.get("keychain_service"),
    )

    parts: List[Dict[str, Any]] = [{"text": STAGE1_VLM_SYSTEM_PROMPT}]
    for idx, fp in enumerate(frame_paths):
        p = ensure_local_file(Path(fp))
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        parts.append({"text": f"Frame index {idx}:"})
        parts.append({"inline_data": {"mime_type": "image/png", "data": b64}})

    base_url = g_cfg.get("base_url", "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
    vlm_model = g_cfg.get("vlm_model", "gemini-3-flash-preview")
    url = f"{base_url}/models/{vlm_model}:generateContent"
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_txt = e.read().decode("utf-8", errors="replace").replace(api_key, "[REDACTED]")
        raise RuntimeError(f"Stage 1 Gemini VLM HTTP {e.code}: {err_txt[:300]}") from None
    except Exception as e:
        raise RuntimeError(f"Stage 1 Gemini VLM error: {str(e).replace(api_key, '[REDACTED]')}") from None

    raw_text = body["candidates"][0]["content"]["parts"][0]["text"].strip()
    if raw_text.startswith("```"):
        raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.S)
    return json.loads(raw_text)


def run_stage1_api(
    pipeline_cfg_path: str = "config/pipeline.yaml",
    shots_cfg_path: str = "config/shots.yaml",
    target_shot: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Run Stage 1 metadata extraction across one or all non-passthrough shots via Gemini REST API."""
    pipeline_cfg = load_yaml(pipeline_cfg_path)
    shots_cfg = load_yaml(shots_cfg_path)
    shots_root = resolve_path(pipeline_cfg["paths"]["shots_work_dir"])

    processed = []
    skipped = []
    for shot in shots_cfg["shots"]:
        sid = shot["id"]
        if target_shot and sid != target_shot:
            continue
        if shot.get("mode") == "passthrough":
            skipped.append(sid)
            continue
        shot_dir = shots_root / sid
        meta_path = shot_dir / "meta.json"
        if meta_path.exists() and not force:
            skipped.append(sid)
            continue
        frame_paths = sorted((shot_dir / "orig_12fps").glob("frame_*.png"))
        if not frame_paths:
            raise RuntimeError(f"No orig_12fps frames found for {sid}; run `python pipeline.py stage0` first.")
        print(f"[STAGE 1] Analyzing {len(frame_paths)} frames for {sid} via VLM...", flush=True)
        meta_list = call_gemini_rest_stage1(frame_paths, pipeline_cfg["api"])
        save_shot_meta(sid, meta_list, pipeline_cfg_path=pipeline_cfg_path, increment_vlm_calls=1)
        processed.append(sid)

    return {"processed_shots": processed, "skipped_shots": skipped}
