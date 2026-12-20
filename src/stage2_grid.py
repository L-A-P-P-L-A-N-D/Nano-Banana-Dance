"""Stage 2: Sliding-window 2x2 grid temporal assembly & slicing engine."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from .prompts import render_stage2_prompt
from .utils import load_yaml, resolve_path, safe_imread_bgr


def compute_shot_batches(
    num_frames: int,
    passthrough_frames: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """Compute sliding-window 2x2 batches for active (non-passthrough) frames of a shot.

    Passthrough frames (no character appearing) are copied directly to gen_12fps in Stage 0 and skipped here.
    Batch 1: first 4 active frames -> outputs gen_{active[0..3]}
    Batch k >= 2: [gen_{prev_active}, active_i, active_{i+1}, active_{i+2}] -> locks top-left anchor, outputs 3 new frames.
    Tail padding: pads remaining slots with orig_{active[-1]}.
    """
    skip_set = set(int(x) for x in (passthrough_frames or []))
    active = [i for i in range(num_frames) if i not in skip_set]
    if not active:
        return []

    batches: List[Dict[str, Any]] = []
    last_active_idx = active[-1]
    n_act = len(active)

    slots_b1 = []
    valid_slots_b1 = []
    for s in range(4):
        if s < n_act:
            f_idx = active[s]
            slots_b1.append({"source": "orig", "frame_idx": f_idx, "is_padding": False})
            valid_slots_b1.append({"quadrant": s, "target_frame_idx": f_idx})
        else:
            slots_b1.append({"source": "orig", "frame_idx": last_active_idx, "is_padding": True})
    batches.append(
        {
            "batch_idx": 1,
            "has_anchor": False,
            "anchor_frame_idx": None,
            "slots": slots_b1,
            "valid_outputs": valid_slots_b1,
        }
    )

    cursor = min(4, n_act)
    b_idx = 2
    while cursor < n_act:
        anchor_idx = active[cursor - 1]
        slots = [{"source": "gen", "frame_idx": anchor_idx, "is_padding": False}]
        valid_outputs = []
        for offset in range(3):
            q = offset + 1  # quadrants 1 (TR), 2 (BL), 3 (BR)
            pos = cursor + offset
            if pos < n_act:
                f_idx = active[pos]
                slots.append({"source": "orig", "frame_idx": f_idx, "is_padding": False})
                valid_outputs.append({"quadrant": q, "target_frame_idx": f_idx})
            else:
                slots.append({"source": "orig", "frame_idx": last_active_idx, "is_padding": True})
        batches.append(
            {
                "batch_idx": b_idx,
                "has_anchor": True,
                "anchor_frame_idx": anchor_idx,
                "slots": slots,
                "valid_outputs": valid_outputs,
            }
        )
        cursor += 3
        b_idx += 1

    return batches


def assemble_2x2_grid(
    panel_paths: List[Path],
    canvas_w: int = 2560,
    canvas_h: int = 1440,
) -> np.ndarray:
    """Assemble 4 16:9 frames into a seamless 2x2 grid with ZERO borders, lines, or text."""
    assert len(panel_paths) == 4, "Expected exactly 4 panel paths for 2x2 grid."
    pw, ph = canvas_w // 2, canvas_h // 2
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    coords = [
        (0, 0),       # 0: Top-Left
        (pw, 0),      # 1: Top-Right
        (0, ph),      # 2: Bottom-Left
        (pw, ph),     # 3: Bottom-Right
    ]
    for path, (ox, oy) in zip(panel_paths, coords):
        img = safe_imread_bgr(path)
        if img.shape[1] != pw or img.shape[0] != ph:
            interp = cv2.INTER_AREA if img.shape[1] > pw else cv2.INTER_LANCZOS4
            img = cv2.resize(img, (pw, ph), interpolation=interp)
        canvas[oy:oy + ph, ox:ox + pw] = img

    return canvas


def build_orig_reference_grid(
    shot_dir: Path,
    batch_spec: Dict[str, Any],
    canvas_w: int = 2560,
    canvas_h: int = 1440,
) -> np.ndarray:
    """Build pure original-frame 2x2 grid corresponding to batch_spec slots (for Stage 3 VLM comparison)."""
    orig_paths = [
        shot_dir / "orig_12fps" / f"frame_{slot['frame_idx']:04d}.png"
        for slot in batch_spec["slots"]
    ]
    return assemble_2x2_grid(orig_paths, canvas_w=canvas_w, canvas_h=canvas_h)


def slice_2x2_grid(
    grid_img: np.ndarray,
    target_w: int = 1920,
    target_h: int = 1080,
) -> List[np.ndarray]:
    """Slice a 2x2 generated grid into 4 16:9 panels scaled back to target_w x target_h."""
    gh, gw = grid_img.shape[:2]
    pw, ph = gw // 2, gh // 2
    quads = [
        grid_img[0:ph, 0:pw],
        grid_img[0:ph, pw:2 * pw],
        grid_img[ph:2 * ph, 0:pw],
        grid_img[ph:2 * ph, pw:2 * pw],
    ]
    out_panels = []
    for q in quads:
        if q.shape[1] != target_w or q.shape[0] != target_h:
            interp = cv2.INTER_LANCZOS4 if q.shape[1] < target_w else cv2.INTER_AREA
            q = cv2.resize(q, (target_w, target_h), interpolation=interp)
        out_panels.append(q)
    return out_panels


def prepare_batch_input(
    shot_id: str,
    batch_idx: int,
    pipeline_cfg_path: str = "config/pipeline.yaml",
    shots_cfg_path: str = "config/shots.yaml",
) -> Dict[str, Any]:
    """Prepare grid_in.png, reference image list, and rendered prompt for a specific (shot_id, batch_idx)."""
    pipeline_cfg = load_yaml(pipeline_cfg_path)
    shots_cfg = load_yaml(shots_cfg_path)
    shot_cfg = next(s for s in shots_cfg["shots"] if s["id"] == shot_id)

    shots_root = resolve_path(pipeline_cfg["paths"]["shots_work_dir"])
    shot_dir = shots_root / shot_id
    orig_frames = sorted((shot_dir / "orig_12fps").glob("frame_*.png"))
    batches = compute_shot_batches(len(orig_frames), passthrough_frames=shot_cfg.get("passthrough_frames", []))
    batch_spec = next(b for b in batches if b["batch_idx"] == batch_idx)

    panel_paths: List[Path] = []
    for slot in batch_spec["slots"]:
        f_idx = slot["frame_idx"]
        if slot["source"] == "gen":
            p = shot_dir / "gen_12fps" / f"frame_{f_idx:04d}.png"
            if not p.exists():
                raise RuntimeError(
                    f"Cannot assemble {shot_id} batch {batch_idx}: previous batch anchor {p} does not exist yet!"
                )
        else:
            p = shot_dir / "orig_12fps" / f"frame_{f_idx:04d}.png"
        panel_paths.append(p)

    cw = int(pipeline_cfg["grid"]["canvas_width"])
    ch = int(pipeline_cfg["grid"]["canvas_height"])
    grid_canvas = assemble_2x2_grid(panel_paths, canvas_w=cw, canvas_h=ch)

    grid_in_path = shot_dir / "grids_in" / f"batch_{batch_idx:02d}_in.png"
    grid_in_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(grid_in_path), grid_canvas)

    orig_ref_grid_path = shot_dir / "grids_in" / f"batch_{batch_idx:02d}_orig_ref.png"
    if batch_idx == 1:
        orig_ref_grid_path = grid_in_path
    else:
        orig_grid = build_orig_reference_grid(shot_dir, batch_spec, canvas_w=cw, canvas_h=ch)
        cv2.imwrite(str(orig_ref_grid_path), orig_grid)

    meta_path = shot_dir / "meta.json"
    meta_by_idx: Dict[int, Dict[str, Any]] = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            for item in json.load(f):
                meta_by_idx[int(item["frame_idx"])] = item

    panel_metas = [meta_by_idx.get(slot["frame_idx"], {}) for slot in batch_spec["slots"]]
    prompt_text = render_stage2_prompt(
        batch_idx=batch_idx,
        panel_metas=panel_metas,
        shot_notes=shot_cfg.get("prompt_notes", ""),
        character_cfg=pipeline_cfg.get("character"),
    )

    prompt_file = shot_dir / "grids_in" / f"batch_{batch_idx:02d}_prompt.txt"
    prompt_file.write_text(prompt_text, encoding="utf-8")

    char_6view_path = resolve_path(pipeline_cfg["paths"]["char_6view"])
    views_dir = resolve_path(pipeline_cfg["paths"]["views_dir"])
    batch_specific_views: List[str] = []
    for slot in batch_spec["slots"]:
        if slot.get("source") == "orig" and not slot.get("is_padding"):
            rv = meta_by_idx.get(slot["frame_idx"], {}).get("ref_view")
            if isinstance(rv, str) and rv and rv not in batch_specific_views:
                batch_specific_views.append(rv)
            elif isinstance(rv, list):
                for v_item in rv:
                    if v_item and v_item not in batch_specific_views:
                        batch_specific_views.append(v_item)
    chosen_views = batch_specific_views if batch_specific_views else shot_cfg.get("ref_views", [])
    local_view_paths = [str(views_dir / v) for v in chosen_views if (views_dir / v).exists()]

    spec_out = {
        "shot_id": shot_id,
        "batch_idx": batch_idx,
        "total_batches_in_shot": len(batches),
        "batch_spec": batch_spec,
        "grid_in_path": str(grid_in_path),
        "orig_ref_grid_path": str(orig_ref_grid_path),
        "char_6view_path": str(char_6view_path),
        "local_view_paths": local_view_paths,
        "prompt_file": str(prompt_file),
        "prompt": prompt_text,
    }
    spec_json_path = shot_dir / "grids_in" / f"batch_{batch_idx:02d}_spec.json"
    spec_json_path.write_text(json.dumps(spec_out, ensure_ascii=False, indent=2), encoding="utf-8")
    return spec_out
