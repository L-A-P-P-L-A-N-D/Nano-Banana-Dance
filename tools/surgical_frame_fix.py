#!/usr/bin/env python3
"""Surgical Frame Continuity Repair & Adaptive Residual Subtitle/Credit Stroke Inpainter CLI.

Supports two non-destructive repair modes on an existing shot's `post_12fps` (or `post_24fps`) sequence:
1. `inpaint-text` : Cleanly erases residual bright/outlined subtitle or staff-credit strokes inside `[x0, y0, x1, y1]`
                    using median-background delta stroke masking + Telea inpainting + soft Gaussian edge feathering.
2. `dual-anchor`  : Re-generates 1 to 2 defective frames (e.g., wrong hand grip, garment fusion, or pose glitch)
                    inside a single 2x2 2K canvas locked between valid preceding and succeeding neighbor anchors!
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api_clients import _generate_with_resilience
from src.stage4_post import encode_final_and_compare_videos
from src.utils import load_yaml, resolve_path, safe_imread_bgr


def clean_residual_text_roi(
    img_bgr: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    thresh_delta: float = 12.0,
) -> np.ndarray:
    """Detect sharp bright/outlined text strokes inside [y0:y1, x0:x1] without blurring surrounding clouds."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    roi = out[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.medianBlur(roi, 31)
    bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY).astype(np.float32)
    diff = gray - bg_gray
    stroke_mask = ((diff > thresh_delta) | ((gray > 185) & (np.abs(diff) > 9.0))).astype(np.uint8) * 255
    if int(np.count_nonzero(stroke_mask)) > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        dil = cv2.dilate(stroke_mask, k, iterations=1)
        inp = cv2.inpaint(roi, dil, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
        alpha = cv2.GaussianBlur(dil.astype(np.float32) / 255.0, (0, 0), sigmaX=1.8)[:, :, None]
        out[y0:y1, x0:x1] = np.clip(
            inp.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha), 0, 255
        ).astype(np.uint8)
    return out


def match_neighbor_color_and_grain(target_bgr: np.ndarray, anchor_a: np.ndarray, anchor_b: np.ndarray, seed: int = 42) -> np.ndarray:
    tf = target_bgr.astype(np.float32)
    ref = 0.5 * (anchor_a.astype(np.float32) + anchor_b.astype(np.float32))
    env_t = cv2.GaussianBlur(tf, (0, 0), sigmaX=56.0)
    env_r = cv2.GaussianBlur(ref, (0, 0), sigmaX=56.0)
    aligned = np.clip(tf + (env_r - env_t) * 0.22, 0.0, 255.0)
    rng = np.random.default_rng(seed)
    grain = rng.normal(0.0, 255.0 * 0.013, size=aligned.shape).astype(np.float32)
    return np.clip(aligned + grain, 0.0, 255.0).astype(np.uint8)


def cmd_inpaint_text(args: argparse.Namespace) -> None:
    p_cfg = load_yaml(args.pipeline_cfg)
    s_cfg = load_yaml(args.shots_cfg)
    shot_dir = resolve_path(p_cfg["paths"]["shots_work_dir"]) / args.shot
    sub = "post_24fps" if args.fps24 else "post_12fps"
    target_dir = shot_dir / sub

    x0, y0, x1, y1 = args.roi
    edited: List[str] = []
    for f_idx in args.frames:
        fp = target_dir / f"frame_{f_idx:04d}.png"
        if not fp.exists():
            raise FileNotFoundError(f"Frame not found: {fp}")
        cleaned = clean_residual_text_roi(safe_imread_bgr(fp), x0, y0, x1, y1, thresh_delta=args.thresh)
        cv2.imwrite(str(fp), cleaned)
        edited.append(str(fp))

    remux = encode_final_and_compare_videos(p_cfg, s_cfg, native24_passthrough_shots="ALL") if args.remux_master else {}
    print(json.dumps({"inpainted_frames": edited, "remux": remux}, ensure_ascii=False, indent=2))


def cmd_dual_anchor(args: argparse.Namespace) -> None:
    p_cfg = load_yaml(args.pipeline_cfg)
    s_cfg = load_yaml(args.shots_cfg)
    shot_dir = resolve_path(p_cfg["paths"]["shots_work_dir"]) / args.shot
    sub = "post_24fps" if args.fps24 else "post_12fps"
    target_dir = shot_dir / sub
    orig_sub = "orig_24fps" if args.fps24 else "orig_12fps"
    orig_dir = shot_dir / orig_sub

    target_w = int(p_cfg["project"]["target_width"])
    target_h = int(p_cfg["project"]["target_height"])
    api_cfg = p_cfg["api"]["gemini_rest"]

    prev_idx = args.prev_anchor
    fix_indices = args.fix_frames
    if not (1 <= len(fix_indices) <= 3):
        raise SystemExit("--fix-frames accepts 1 to 3 consecutive frame indices.")
    next_idx = args.next_anchor

    prev_img = safe_imread_bgr(target_dir / f"frame_{prev_idx:04d}.png")
    next_img = safe_imread_bgr(target_dir / f"frame_{next_idx:04d}.png")

    # Build 2x2 canvas:
    # - 1 frame fix : [TL=LOCKED prev, TR=orig_fix0, BL=LOCKED next, BR=LOCKED next]
    # - 2 frame fix : [TL=LOCKED prev, TR=orig_fix0, BL=orig_fix1,   BR=LOCKED next]
    # - 3 frame fix : [TL=LOCKED prev, TR=orig_fix0, BL=orig_fix1,   BR=orig_fix2  ] + Image 2 = LOCKED next
    orig_fixes = [safe_imread_bgr(orig_dir / f"frame_{idx:04d}.png") for idx in fix_indices]
    if len(fix_indices) == 1:
        panels = [prev_img, orig_fixes[0], next_img, next_img]
        slot_desc = "TL is LOCKED preceding frame; BL and BR are LOCKED succeeding frame; REDRAW ONLY Top-Right (TR)!"
        extract_quads = [(1, fix_indices[0])]
    elif len(fix_indices) == 2:
        panels = [prev_img, orig_fixes[0], orig_fixes[1], next_img]
        slot_desc = "TL is LOCKED preceding frame; BR is LOCKED succeeding frame; REDRAW ONLY Top-Right (TR) and Bottom-Left (BL)!"
        extract_quads = [(1, fix_indices[0]), (2, fix_indices[1])]
    else:
        panels = [prev_img, orig_fixes[0], orig_fixes[1], orig_fixes[2]]
        slot_desc = "TL is LOCKED preceding frame; Image 2 is LOCKED succeeding frame; REDRAW Top-Right (TR), Bottom-Left (BL), and Bottom-Right (BR)!"
        extract_quads = [(1, fix_indices[0]), (2, fix_indices[1]), (3, fix_indices[2])]

    p720 = [cv2.resize(im, (1280, 720), interpolation=cv2.INTER_AREA) for im in panels]
    grid_in = np.vstack([np.hstack([p720[0], p720[1]]), np.hstack([p720[2], p720[3]])])

    cdir = resolve_path("work/surgical_fixes")
    cdir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.shot}_{'_'.join(str(i) for i in fix_indices)}"
    gin_p = cdir / f"fix_{tag}_in.png"
    next_p = cdir / f"fix_{tag}_next.jpg"
    gout_p = cdir / f"fix_{tag}_out.jpg"
    cv2.imwrite(str(gin_p), grid_in)
    cv2.imwrite(str(next_p), next_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    char_sheet = resolve_path(p_cfg["paths"]["char_6view"])
    ref_list = [gin_p, next_p] + ([char_sheet] if char_sheet.exists() else [])

    prompt = (
        "You are a master 2D Japanese anime director performing surgical frame continuity repair.\n\n"
        f"Image 1 is a seamless 2x2 16:9 grid: {slot_desc}\n"
        "Image 2 is the LOCKED succeeding target-character keyframe.\n"
        "Image 3 is the target character 6-view sheet.\n\n"
        f"REPAIR INSTRUCTION: {args.instruction}\n"
        "- Keep all LOCKED panels 100% pixel-identical.\n"
        "- Ensure seamless pose, lighting, and costume continuity between the locked preceding and succeeding anchors, completely erasing any original character remnants or overlay text.\n"
        "- Output a seamless 2x2 16:9 image with ZERO grid lines, borders, or text."
    )
    _generate_with_resilience(
        prompt=prompt,
        image_paths=ref_list,
        out_path=gout_p,
        primary_model=api_cfg.get("image_model", "gemini-nano-banana-3"),
        base_url=api_cfg.get("base_url", "https://generativelanguage.googleapis.com/v1beta"),
        api_key_env=api_cfg.get("api_key_env", "GEMINI_API_KEY"),
        keychain_service=api_cfg.get("keychain_service"),
    )

    g = safe_imread_bgr(gout_p)
    gh, gw = g.shape[:2]
    quads = [g[:gh // 2, :gw // 2], g[:gh // 2, gw // 2:], g[gh // 2:, :gw // 2], g[gh // 2:, gw // 2:]]
    updated = []
    for q_idx, f_idx in extract_quads:
        panel_1080 = cv2.resize(quads[q_idx], (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        aligned = match_neighbor_color_and_grain(panel_1080, prev_img, next_img, seed=900 + f_idx)
        fp = target_dir / f"frame_{f_idx:04d}.png"
        cv2.imwrite(str(fp), aligned)
        updated.append(str(fp))

    remux = encode_final_and_compare_videos(p_cfg, s_cfg, native24_passthrough_shots="ALL") if args.remux_master else {}
    print(json.dumps({"repaired_frames": updated, "remux": remux}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Surgical Dual-Anchor Frame Continuity Repair & Residual Text Inpainter")
    parser.add_argument("--pipeline-cfg", default="config/pipeline.yaml")
    parser.add_argument("--shots-cfg", default="config/shots.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_txt = sub.add_parser("inpaint-text", help="Erase residual subtitle/credit strokes inside a bounding box")
    p_txt.add_argument("--shot", required=True)
    p_txt.add_argument("--frames", nargs="+", type=int, required=True, help="Frame indices to clean")
    p_txt.add_argument("--roi", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"), required=True)
    p_txt.add_argument("--thresh", type=float, default=12.0)
    p_txt.add_argument("--fps24", action="store_true", help="Operate on post_24fps instead of post_12fps")
    p_txt.add_argument("--remux-master", action="store_true")

    p_da = sub.add_parser("dual-anchor", help="Regenerate 1-3 defective frames locked between preceding and succeeding anchors")
    p_da.add_argument("--shot", required=True)
    p_da.add_argument("--prev-anchor", type=int, required=True)
    p_da.add_argument("--fix-frames", nargs="+", type=int, required=True, help="1 to 3 frame indices to repair")
    p_da.add_argument("--next-anchor", type=int, required=True)
    p_da.add_argument("--instruction", required=True, help="Specific pose/hand/costume repair instruction")
    p_da.add_argument("--fps24", action="store_true", help="Operate on post_24fps/orig_24fps instead of 12fps")
    p_da.add_argument("--remux-master", action="store_true")

    args = parser.parse_args()
    if args.command == "inpaint-text":
        cmd_inpaint_text(args)
    else:
        cmd_dual_anchor(args)


if __name__ == "__main__":
    main()
