"""Stage 3: Dual-gate quality control (CPU SSIM Gate 1 + VLM Judge Gate 2) and 3-attempt circuit breaker."""

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
from skimage.metrics import structural_similarity as compute_ssim

from .stage2_grid import compute_shot_batches, slice_2x2_grid
from .utils import load_state, load_yaml, resolve_path, safe_imread_bgr, save_state


def check_gate1_anchor_ssim(
    anchor_frame_path: Path,
    grid_out_path: Path,
) -> float:
    """Compute structural similarity (SSIM) between input anchor frame and top-left quadrant of grid_out."""
    anchor_img = safe_imread_bgr(anchor_frame_path)
    grid_img = safe_imread_bgr(grid_out_path)

    gh, gw = grid_img.shape[:2]
    pw, ph = gw // 2, gh // 2
    tl_quad = grid_img[0:ph, 0:pw]

    if anchor_img.shape[1] != pw or anchor_img.shape[0] != ph:
        interp = cv2.INTER_AREA if anchor_img.shape[1] > pw else cv2.INTER_LANCZOS4
        anchor_resized = cv2.resize(anchor_img, (pw, ph), interpolation=interp)
    else:
        anchor_resized = anchor_img

    score = compute_ssim(anchor_resized, tl_quad, channel_axis=2, data_range=255)
    return float(round(float(score), 4))


def evaluate_vlm_verdict(
    vlm_result: Dict[str, Any],
    qc_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Apply pass/fail scoring logic to VLM JSON verdict."""
    id_score = float(vlm_result.get("identity_score", 0))
    pose_score = float(vlm_result.get("pose_alignment_score", 0))
    light_score = float(vlm_result.get("lighting_integration_score", 0))
    defects = list(vlm_result.get("critical_defects", []) or [])
    forbidden = set(qc_cfg.get("critical_defects", []))
    matched_defects = [d for d in defects if d in forbidden]

    min_id = float(qc_cfg.get("min_identity_score", 7))
    min_pose = float(qc_cfg.get("min_pose_alignment_score", 7))

    passed = (id_score >= min_id) and (pose_score >= min_pose) and (len(matched_defects) == 0)
    composite = round(id_score * 0.4 + pose_score * 0.4 + light_score * 0.2, 3)

    return {
        "pass": passed,
        "identity_score": id_score,
        "pose_alignment_score": pose_score,
        "lighting_integration_score": light_score,
        "composite_score": composite,
        "critical_defects": defects,
        "blocking_defects": matched_defects,
        "notes": str(vlm_result.get("notes", "")),
    }


def _commit_grid_to_gen_frames(
    grid_out_path: Path,
    shot_dir: Path,
    batch_spec: Dict[str, Any],
    target_w: int,
    target_h: int,
) -> List[str]:
    grid_img = safe_imread_bgr(grid_out_path)
    panels = slice_2x2_grid(grid_img, target_w=target_w, target_h=target_h)
    written: List[str] = []
    (shot_dir / "gen_12fps").mkdir(parents=True, exist_ok=True)
    for item in batch_spec["valid_outputs"]:
        q = int(item["quadrant"])
        f_idx = int(item["target_frame_idx"])
        out_frame_path = shot_dir / "gen_12fps" / f"frame_{f_idx:04d}.png"
        cv2.imwrite(str(out_frame_path), panels[q])
        written.append(str(out_frame_path))

    b_idx = int(batch_spec["batch_idx"])
    final_grid_path = shot_dir / "grids_out" / f"batch_{b_idx:02d}_out.png"
    final_grid_path.parent.mkdir(parents=True, exist_ok=True)
    if grid_out_path.resolve() != final_grid_path.resolve():
        shutil.copy2(grid_out_path, final_grid_path)
    return written


def record_attempt_and_decide(
    shot_id: str,
    batch_idx: int,
    candidate_grid_path: str,
    vlm_verdict: Optional[Dict[str, Any]] = None,
    gate1_only: bool = False,
    pipeline_cfg_path: str = "config/pipeline.yaml",
    shots_cfg_path: str = "config/shots.yaml",
) -> Dict[str, Any]:
    """Run Gate 1 (CPU SSIM) and optionally Gate 2 (VLM verdict) with 3-retry circuit breaker."""
    pipeline_cfg = load_yaml(pipeline_cfg_path)
    shots_cfg = load_yaml(shots_cfg_path)
    shot_cfg = next((s for s in shots_cfg.get("shots", []) if s["id"] == shot_id), {})
    qc_cfg = pipeline_cfg["qc"]
    max_retries = int(qc_cfg.get("max_retries", 3))
    ssim_thresh = float(qc_cfg.get("ssim_anchor_threshold", 0.78))
    target_w = int(pipeline_cfg["project"]["target_width"])
    target_h = int(pipeline_cfg["project"]["target_height"])

    shots_root = resolve_path(pipeline_cfg["paths"]["shots_work_dir"])
    shot_dir = shots_root / shot_id
    orig_frames = sorted((shot_dir / "orig_12fps").glob("frame_*.png"))
    batches = compute_shot_batches(len(orig_frames), passthrough_frames=shot_cfg.get("passthrough_frames", []))
    batch_spec = next(b for b in batches if b["batch_idx"] == batch_idx)

    state_path = resolve_path(pipeline_cfg["paths"]["state_file"])
    state = load_state(state_path)
    b_state = (
        state["shots"]
        .setdefault(shot_id, {})
        .setdefault("batches", {})
        .setdefault(str(batch_idx), {"status": "pending", "attempts": []})
    )

    cand_src = Path(candidate_grid_path)
    if not cand_src.exists():
        raise FileNotFoundError(f"Candidate grid file missing: {cand_src}")

    attempts: List[Dict[str, Any]] = b_state["attempts"]
    if not gate1_only and attempts and attempts[-1].get("stage") == "awaiting_vlm":
        attempt_rec = attempts[-1]
        attempt_num = int(attempt_rec["attempt"])
        stored_cand = Path(attempt_rec["grid_path"])
    else:
        attempt_num = len(attempts) + 1
        stored_cand = shot_dir / "grids_out" / f"batch_{batch_idx:02d}_try{attempt_num}.png"
        stored_cand.parent.mkdir(parents=True, exist_ok=True)
        if cand_src.resolve() != stored_cand.resolve():
            shutil.copy2(cand_src, stored_cand)

        state["metrics"]["image_gen_calls"] = int(state["metrics"].get("image_gen_calls", 0)) + 1
        if attempt_num >= 2:
            state["metrics"]["image_gen_retries"] = int(state["metrics"].get("image_gen_retries", 0)) + 1

        ssim_val: Optional[float] = None
        gate1_passed = True
        if batch_spec["has_anchor"]:
            anchor_p = shot_dir / "gen_12fps" / f"frame_{int(batch_spec['anchor_frame_idx']):04d}.png"
            ssim_val = check_gate1_anchor_ssim(anchor_p, stored_cand)
            state["metrics"]["anchor_ssim_records"].append(
                {
                    "shot_id": shot_id,
                    "batch_idx": batch_idx,
                    "attempt": attempt_num,
                    "ssim": ssim_val,
                }
            )
            gate1_passed = ssim_val >= ssim_thresh

        attempt_rec = {
            "attempt": attempt_num,
            "grid_path": str(stored_cand),
            "anchor_ssim": ssim_val,
            "gate1_passed": gate1_passed,
            "stage": "gate1_failed" if not gate1_passed else "awaiting_vlm",
            "vlm": None,
            "passed": False,
        }
        attempts.append(attempt_rec)

        if not gate1_passed:
            return _finalize_or_retry(
                state, state_path, b_state, shot_id, batch_idx, shot_dir, batch_spec, max_retries, target_w, target_h
            )

        if gate1_only and vlm_verdict is None:
            save_state(state_path, state)
            return {
                "action": "PROCEED_TO_GATE2_VLM",
                "shot_id": shot_id,
                "batch_idx": batch_idx,
                "attempt": attempt_num,
                "anchor_ssim": ssim_val,
                "grid_path": str(stored_cand),
            }

    if vlm_verdict is None:
        raise ValueError("vlm_verdict is required when completing Gate 2.")

    state["metrics"]["vlm_calls"] = int(state["metrics"].get("vlm_calls", 0)) + 1
    eval_res = evaluate_vlm_verdict(vlm_verdict, qc_cfg)
    attempt_rec["vlm"] = eval_res
    attempt_rec["stage"] = "evaluated"
    attempt_rec["passed"] = bool(attempt_rec["gate1_passed"] and eval_res["pass"])

    return _finalize_or_retry(
        state, state_path, b_state, shot_id, batch_idx, shot_dir, batch_spec, max_retries, target_w, target_h
    )


def _finalize_or_retry(
    state: Dict[str, Any],
    state_path: Path,
    b_state: Dict[str, Any],
    shot_id: str,
    batch_idx: int,
    shot_dir: Path,
    batch_spec: Dict[str, Any],
    max_retries: int,
    target_w: int,
    target_h: int,
) -> Dict[str, Any]:
    attempts: List[Dict[str, Any]] = b_state["attempts"]
    latest = attempts[-1]

    if latest["passed"]:
        written = _commit_grid_to_gen_frames(
            Path(latest["grid_path"]), shot_dir, batch_spec, target_w, target_h
        )
        b_state["status"] = "passed"
        b_state["selected_attempt"] = latest["attempt"]
        b_state["written_frames"] = written
        save_state(state_path, state)
        return {
            "action": "PASSED_AND_COMMITTED",
            "shot_id": shot_id,
            "batch_idx": batch_idx,
            "attempt": latest["attempt"],
            "anchor_ssim": latest["anchor_ssim"],
            "written_frames": written,
        }

    if len(attempts) < max_retries:
        b_state["status"] = "retrying"
        save_state(state_path, state)
        return {
            "action": "RETRY_REQUIRED",
            "shot_id": shot_id,
            "batch_idx": batch_idx,
            "anchor_ssim": latest["anchor_ssim"],
            "attempt": latest["attempt"],
            "remaining_retries": max_retries - len(attempts),
            "reason": "gate1_ssim_low" if not latest["gate1_passed"] else latest["vlm"],
        }

    def _rank_key(a: Dict[str, Any]):
        vlm_comp = a["vlm"]["composite_score"] if a.get("vlm") else -1.0
        ssim_score = a["anchor_ssim"] if a.get("anchor_ssim") is not None else 0.0
        return (1 if a.get("gate1_passed") else 0, vlm_comp, ssim_score)

    best_attempt = max(attempts, key=_rank_key)
    written = _commit_grid_to_gen_frames(
        Path(best_attempt["grid_path"]), shot_dir, batch_spec, target_w, target_h
    )

    manual_dir = shot_dir / "manual_fix" / f"batch_{batch_idx:02d}"
    manual_dir.mkdir(parents=True, exist_ok=True)
    grid_in_p = shot_dir / "grids_in" / f"batch_{batch_idx:02d}_in.png"
    if grid_in_p.exists():
        shutil.copy2(grid_in_p, manual_dir / grid_in_p.name)
    for a in attempts:
        gp = Path(a["grid_path"])
        if gp.exists():
            shutil.copy2(gp, manual_dir / gp.name)
    (manual_dir / "attempts_log.json").write_text(
        json.dumps(attempts, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    affected_frames = [int(x["target_frame_idx"]) for x in batch_spec["valid_outputs"]]
    cb_event = {
        "shot_id": shot_id,
        "batch_idx": batch_idx,
        "affected_12fps_frames": affected_frames,
        "selected_attempt": best_attempt["attempt"],
        "best_composite_score": best_attempt["vlm"]["composite_score"] if best_attempt.get("vlm") else None,
        "manual_fix_dir": str(manual_dir),
    }
    state["metrics"]["circuit_breaker_events"].append(cb_event)
    b_state["status"] = "circuit_breaker_fallback"
    b_state["selected_attempt"] = best_attempt["attempt"]
    b_state["written_frames"] = written
    save_state(state_path, state)

    return {
        "action": "CIRCUIT_BREAKER_COMMITTED_BEST",
        "shot_id": shot_id,
        "batch_idx": batch_idx,
        "selected_attempt": best_attempt["attempt"],
        "affected_frames": affected_frames,
        "manual_fix_dir": str(manual_dir),
    }
