"""Stage 0: Environment initialization, 6-view auto-slicing, black-bar detection, and HD frame extraction."""

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from .utils import (
    ensure_project_dirs,
    get_ffmpeg_binaries,
    load_state,
    load_yaml,
    resolve_path,
    safe_imread_bgr,
    save_state,
)


VIEW_GRID_NAMES = [
    ["ref_front.png", "ref_side_left.png", "ref_top.png"],     # Top row: left, mid, right
    ["ref_back.png", "ref_side_right.png", "ref_bottom.png"],  # Bottom row: left, mid, right
]


def _cpu_inpaint_corner_text(img_bgr: np.ndarray, zone: str) -> np.ndarray:
    """Erase fine white/outlined staff credit text inside a corner ROI on character-free passthrough frames."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    if zone == "bottom_left":
        x0, y0, x1, y1 = 0, int(h * 0.56), int(w * 0.28), h
    elif zone == "bottom_right":
        x0, y0, x1, y1 = int(w * 0.70), int(h * 0.68), w, h
    elif zone == "top_right":
        x0, y0, x1, y1 = int(w * 0.76), 0, w, int(h * 0.32)
    else:
        return out

    roi = out[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    bg_med = cv2.medianBlur(gray, 25)
    diff = cv2.absdiff(gray, bg_med)
    stroke_mask = ((diff > 16) | ((gray > 205) & (diff > 9))).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    stroke_mask = cv2.dilate(stroke_mask, kernel, iterations=1)

    if int(np.count_nonzero(stroke_mask)) > 0:
        inpainted = cv2.inpaint(roi, stroke_mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
        soft = cv2.GaussianBlur(inpainted, (0, 0), sigmaX=1.5)
        alpha = (cv2.GaussianBlur(stroke_mask.astype(np.float32) / 255.0, (0, 0), sigmaX=2.0))[:, :, None]
        blended = (roi.astype(np.float32) * (1.0 - alpha) + soft.astype(np.float32) * alpha).astype(np.uint8)
        out[y0:y1, x0:x1] = blended
    return out


def auto_slice_6views(char_6view_path: Path, views_dir: Path) -> Dict[str, Any]:
    """Slice 6 character views using OpenCV contour detection with clean white mask isolation."""
    img = safe_imread_bgr(char_6view_path)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fg_mask = (gray < 245).astype(np.uint8) * 255

    selected_boxes: List[Tuple[int, int, int, int, np.ndarray]] = []
    method_used = "proportional_fallback"

    for ksize in [19, 15, 11, 9, 7, 5, 3, 1]:
        if ksize > 1:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
            dilated = cv2.dilate(fg_mask, kernel, iterations=1)
        else:
            dilated = fg_mask.copy()
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(dilated, connectivity=8)

        major = []
        minor = []
        min_major_area = max(800, int(h * w * 0.004))
        for lbl in range(1, num_labels):
            x, y, bw, bh, area = stats[lbl]
            if area >= min_major_area:
                major.append([lbl, x, y, bw, bh, area, centroids[lbl][0], centroids[lbl][1]])
            elif area >= 15:
                minor.append([lbl, x, y, bw, bh, area, centroids[lbl][0], centroids[lbl][1]])

        if len(major) == 6:
            masks = [(labels == m[0]).astype(np.uint8) * 255 for m in major]
            for mn in minor:
                mx, my = mn[6], mn[7]
                best_i = 0
                best_dist = 1e18
                for idx_m, m in enumerate(major):
                    bx0, by0, bx1, by1 = m[1], m[2], m[1] + m[3], m[2] + m[4]
                    dx = max(bx0 - mx, 0.0, mx - bx1)
                    dy = max(by0 - my, 0.0, my - by1)
                    d = dx * dx + dy * dy
                    if d < best_dist:
                        best_dist = d
                        best_i = idx_m
                masks[best_i] = np.maximum(masks[best_i], (labels == mn[0]).astype(np.uint8) * 255)

            candidates = []
            for idx_m, m in enumerate(major):
                ys, xs = np.where(masks[idx_m] > 0)
                x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
                candidates.append((x0, y0, x1 - x0, y1 - y0, m[5], m[6], m[7], masks[idx_m]))

            candidates.sort(key=lambda c: c[6])
            top_row = sorted(candidates[:3], key=lambda c: c[5])
            bot_row = sorted(candidates[3:], key=lambda c: c[5])
            ordered = top_row + bot_row
            selected_boxes = [(c[0], c[1], c[2], c[3], c[7]) for c in ordered]
            method_used = f"contour_connected_components_k{ksize}"
            break

    views_dir.mkdir(parents=True, exist_ok=True)
    report_items = []

    if len(selected_boxes) == 6:
        idx = 0
        for r in range(2):
            for c in range(3):
                name = VIEW_GRID_NAMES[r][c]
                x, y, bw, bh, comp_mask = selected_boxes[idx]
                idx += 1
                clean_canvas = np.full_like(img, 255)
                clean_canvas[comp_mask > 0] = img[comp_mask > 0]

                sub_gray = cv2.cvtColor(clean_canvas[y:y + bh, x:x + bw], cv2.COLOR_BGR2GRAY)
                ys, xs = np.where(sub_gray < 248)
                if len(xs) > 0 and len(ys) > 0:
                    tx0 = x + int(xs.min())
                    ty0 = y + int(ys.min())
                    tx1 = x + int(xs.max()) + 1
                    ty1 = y + int(ys.max()) + 1
                else:
                    tx0, ty0, tx1, ty1 = x, y, x + bw, y + bh

                pad = 24
                crop = clean_canvas[max(0, ty0 - pad):min(h, ty1 + pad), max(0, tx0 - pad):min(w, tx1 + pad)]
                if crop.shape[0] < ty1 - ty0 + 2 * pad or crop.shape[1] < tx1 - tx0 + 2 * pad:
                    crop = cv2.copyMakeBorder(
                        clean_canvas[ty0:ty1, tx0:tx1],
                        pad, pad, pad, pad,
                        cv2.BORDER_CONSTANT,
                        value=(255, 255, 255),
                    )
                out_p = views_dir / name
                cv2.imwrite(str(out_p), crop)
                report_items.append({"name": name, "bbox": [tx0, ty0, tx1 - tx0, ty1 - ty0], "size": [crop.shape[1], crop.shape[0]]})
    else:
        cell_w, cell_h = w // 3, h // 2
        for r in range(2):
            for c in range(3):
                name = VIEW_GRID_NAMES[r][c]
                x0, y0 = c * cell_w, r * cell_h
                x1 = w if c == 2 else (c + 1) * cell_w
                y1 = h if r == 1 else (r + 1) * cell_h
                crop = cv2.copyMakeBorder(
                    img[y0:y1, x0:x1], 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255)
                )
                out_p = views_dir / name
                cv2.imwrite(str(out_p), crop)
                report_items.append({"name": name, "bbox": [x0, y0, x1 - x0, y1 - y0], "size": [crop.shape[1], crop.shape[0]]})

    return {"method": method_used, "views": report_items}


def detect_black_bars(ffmpeg_bin: str, video_path: Path) -> Tuple[int, int, int, int]:
    """Detect active non-black video region (w, h, x, y) across sampled frames using OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source video: {video_path}")

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    sample_indices = np.linspace(0, max(0, total_frames - 1), num=min(20, max(1, total_frames)), dtype=int)
    max_gray = np.zeros((orig_h, orig_w), dtype=np.uint8)

    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok and frame is not None:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            max_gray = np.maximum(max_gray, g)
    cap.release()

    row_active = np.where(max_gray.max(axis=1) > 16)[0]
    col_active = np.where(max_gray.max(axis=0) > 16)[0]
    if len(row_active) == 0 or len(col_active) == 0:
        return orig_w, orig_h, 0, 0

    y0, y1 = int(row_active[0]), int(row_active[-1]) + 1
    x0, x1 = int(col_active[0]), int(col_active[-1]) + 1

    if y0 < 4:
        y0 = 0
    if orig_h - y1 < 4:
        y1 = orig_h
    if x0 < 4:
        x0 = 0
    if orig_w - x1 < 4:
        x1 = orig_w

    x0 = (x0 // 2) * 2
    y0 = (y0 // 2) * 2
    cw = ((x1 - x0) // 2) * 2
    ch = ((y1 - y0) // 2) * 2
    return cw, ch, x0, y0


def extract_audio_and_master_frames(
    pipeline_cfg: Dict[str, Any],
    shots_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    ffmpeg_bin, _ = get_ffmpeg_binaries()
    paths = pipeline_cfg["paths"]
    source_video = resolve_path(paths["source_video"])
    audio_out = resolve_path(paths["audio_file"])
    work_dir = resolve_path(paths["work_dir"])

    target_w = int(pipeline_cfg["project"]["target_width"])
    target_h = int(pipeline_cfg["project"]["target_height"])
    native_fps = int(pipeline_cfg["project"]["native_fps"])
    work_fps = int(pipeline_cfg["project"]["work_fps"])
    stride = max(1, native_fps // work_fps)

    t0 = float(shots_cfg["timeline"].get("t0_offset_sec", 0.0))
    shots = shots_cfg["shots"]
    min_start = t0 + min(float(s["start_sec"]) for s in shots)
    max_end = t0 + max(float(s["end_sec"]) for s in shots)
    duration = max_end - min_start

    cw, ch, cx, cy = detect_black_bars(ffmpeg_bin, source_video)
    vf_parts = [f"crop={cw}:{ch}:{cx}:{cy}"]
    vf_parts.append(
        f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={target_w}:{target_h},"
        f"fps={native_fps}"
    )
    vf_chain = ",".join(vf_parts)

    audio_out.parent.mkdir(parents=True, exist_ok=True)
    cmd_audio = [
        ffmpeg_bin, "-y",
        "-ss", f"{min_start:.6f}",
        "-t", f"{duration:.6f}",
        "-i", str(source_video),
        "-vn", "-c:a", "aac", "-b:a", "192k",
        str(audio_out),
    ]
    subprocess.run(cmd_audio, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    master_24_dir = work_dir / "master_24fps"
    if master_24_dir.exists():
        shutil.rmtree(master_24_dir)
    master_24_dir.mkdir(parents=True, exist_ok=True)

    cmd_frames = [
        ffmpeg_bin, "-y",
        "-ss", f"{min_start:.6f}",
        "-t", f"{duration:.6f}",
        "-i", str(source_video),
        "-vf", vf_chain,
        "-start_number", "0",
        str(master_24_dir / "frame_%05d.png"),
    ]
    subprocess.run(cmd_frames, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    master_frames = sorted(master_24_dir.glob("frame_*.png"))
    total_24 = len(master_frames)
    expected_24 = int(round(duration * native_fps))

    if total_24 == 0:
        raise RuntimeError("No frames extracted from source video!")
    while len(master_frames) < expected_24:
        dup_path = master_24_dir / f"frame_{len(master_frames):05d}.png"
        shutil.copy2(master_frames[-1], dup_path)
        master_frames.append(dup_path)
    if len(master_frames) > expected_24:
        for extra in master_frames[expected_24:]:
            extra.unlink()
        master_frames = master_frames[:expected_24]

    shots_root = resolve_path(paths["shots_work_dir"])
    shot_summaries = {}

    for shot in shots:
        shot_id = shot["id"]
        rel_s = (t0 + float(shot["start_sec"])) - min_start
        rel_e = (t0 + float(shot["end_sec"])) - min_start
        idx24_start = int(round(rel_s * work_fps)) * stride
        idx24_end = int(round(rel_e * work_fps)) * stride
        idx24_start = max(0, min(len(master_frames), idx24_start))
        idx24_end = max(idx24_start, min(len(master_frames), idx24_end))

        shot_dir = shots_root / shot_id
        dir_24 = shot_dir / "orig_24fps"
        dir_12 = shot_dir / "orig_12fps"
        gen_12 = shot_dir / "gen_12fps"

        expected_24_cnt = idx24_end - idx24_start
        expected_12_cnt = len(range(idx24_start, idx24_end, stride))
        existing_12 = sorted(dir_12.glob("frame_*.png")) if dir_12.exists() else []
        existing_24 = sorted(dir_24.glob("frame_*.png")) if dir_24.exists() else []

        if len(existing_12) == expected_12_cnt and len(existing_24) == expected_24_cnt and expected_12_cnt > 0:
            num_12 = expected_12_cnt
        else:
            for d in [dir_24, dir_12]:
                if d.exists():
                    shutil.rmtree(d)
                d.mkdir(parents=True, exist_ok=True)

            slice_24 = master_frames[idx24_start:idx24_end]
            for local_i, src_p in enumerate(slice_24):
                shutil.copy2(src_p, dir_24 / f"frame_{local_i:04d}.png")

            slice_12 = slice_24[0::stride]
            for local_k, src_p in enumerate(slice_12):
                shutil.copy2(src_p, dir_12 / f"frame_{local_k:04d}.png")
            num_12 = len(slice_12)

        is_passthrough = (shot.get("mode") == "passthrough")
        pt_frames = [int(x) for x in shot.get("passthrough_frames", [])]
        erase_zone = str(shot.get("passthrough_erase_text_zone", "none"))

        if is_passthrough:
            gen_12.mkdir(parents=True, exist_ok=True)
            for src_p in sorted(dir_12.glob("frame_*.png")):
                dst_p = gen_12 / src_p.name
                if not dst_p.exists():
                    shutil.copy2(src_p, dst_p)
            num_batches = 0
        else:
            if pt_frames:
                gen_12.mkdir(parents=True, exist_ok=True)
                for f_idx in pt_frames:
                    src_p = dir_12 / f"frame_{f_idx:04d}.png"
                    dst_p = gen_12 / f"frame_{f_idx:04d}.png"
                    if src_p.exists():
                        if erase_zone in ("bottom_left", "bottom_right", "top_right"):
                            im_pt = safe_imread_bgr(src_p)
                            im_pt = _cpu_inpaint_corner_text(im_pt, erase_zone)
                            cv2.imwrite(str(dst_p), im_pt)
                        else:
                            shutil.copy2(src_p, dst_p)
            n_active = len([i for i in range(num_12) if i not in set(pt_frames)])
            if n_active == 0:
                num_batches = 0
            elif n_active <= 4:
                num_batches = 1
            else:
                num_batches = 1 + ((n_active - 4 + 2) // 3)

        shot_summaries[shot_id] = {
            "mode": shot.get("mode", "replace"),
            "passthrough_frames": pt_frames,
            "global_24fps_range": [idx24_start, idx24_end],
            "count_24fps": expected_24_cnt,
            "count_12fps": num_12,
            "expected_batches": num_batches,
        }

    return {
        "crop_detected": {"w": cw, "h": ch, "x": cx, "y": cy},
        "master_24fps_count": len(master_frames),
        "shots": shot_summaries,
    }


def run_stage0(
    pipeline_cfg_path: str = "config/pipeline.yaml",
    shots_cfg_path: str = "config/shots.yaml",
) -> Dict[str, Any]:
    pipeline_cfg = load_yaml(pipeline_cfg_path)
    shots_cfg = load_yaml(shots_cfg_path)
    ensure_project_dirs(pipeline_cfg, shots_cfg)

    state_path = resolve_path(pipeline_cfg["paths"]["state_file"])
    state = load_state(state_path)

    views_info = auto_slice_6views(
        resolve_path(pipeline_cfg["paths"]["char_6view"]),
        resolve_path(pipeline_cfg["paths"]["views_dir"]),
    )
    video_info = extract_audio_and_master_frames(pipeline_cfg, shots_cfg)

    state["stage0_completed"] = True
    state["stage0_summary"] = {
        "views": views_info,
        "video": video_info,
    }
    for shot in shots_cfg["shots"]:
        sid = shot["id"]
        s_entry = state["shots"].setdefault(sid, {})
        s_entry.update(video_info["shots"][sid])
        if shot.get("mode") == "passthrough":
            s_entry["meta_completed"] = True
            s_entry["batches"] = {}
        else:
            s_entry.setdefault("meta_completed", False)
            s_entry.setdefault("batches", {})
        s_entry.setdefault("post_completed", False)

    save_state(state_path, state)
    return state["stage0_summary"]


if __name__ == "__main__":
    summary = run_stage0()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
