#!/usr/bin/env python3
"""Dual-Anchor Single-Canvas 2x2 True Native 24fps (1-on-1) Sakuga In-Betweening & Wind-Flow Cloth Breakup CLI.

Converts 12fps (1-on-2 duplicated) shots into true 24fps (1-on-1) sakuga by generating every odd 24fps
in-between frame inside a dual-anchored 2x2 2K canvas:
  [ Top-Left = LOCKED K_0 (even)  | Top-Right = IN-BETWEEN G_1 (odd, DISOpticalFlow 50% midpoint guided) ]
  [ Bottom-Left = LOCKED K_1      | Bottom-Right = IN-BETWEEN G_3 (odd, DISOpticalFlow 50% midpoint guided) ]
  + Image 2 = LOCKED K_2 (next keyframe lookahead anchor!)
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api_clients import _generate_with_resilience
from src.stage4_post import encode_final_and_compare_videos
from src.utils import load_yaml, resolve_path, safe_imread_bgr


MODE_DIRECTIVES: Dict[str, str] = {
    "wind_dive": (
        "- AERODYNAMIC HIGH-SPEED WIND-BLOWN COAT & TWIN-TAIL FLOW BREAKUP: Redraw TR and BR as crisp 100% pure 2D "
        "cel-shaded sakuga in-between frames with zero ghosting or double-edges! Add high-frequency aerodynamic S-wave "
        "fluttering ripples along her oversized white-grey hooded coat hems, hood, black straps, and warm-brown twin-tails "
        "whipping in the rushing airstream between the surrounding keyframes."
    ),
    "closeup_hands": (
        "- EXPRESSIVE 5-FINGER HAND ACTING & PROP CONTINUITY: Redraw TR and BR as razor-sharp 2D cel-shaded in-betweens "
        "with exact 5-finger anatomy, black fingerless glove details, subtle facial micro-expression progression, and "
        "exact midpoint trajectory/spin of any foreground or tumbling story prop."
    ),
    "gentle_breeze": (
        "- LYRICAL NIGHT-BREEZE HAIR & COAT WAVE CONTINUITY: Redraw TR and BR as crisp, clean 2D cel-shaded anime "
        "in-between frames with smooth traveling breeze waves through her twin-tails, fluffy tail, and white-grey hooded "
        "coat hem, plus natural parallax pan of the background scenery."
    ),
}


def optical_flow_midpoint(img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray:
    """Compute bidirectional CPU DISOpticalFlow 50% temporal midpoint guide between two 1920x1080 frames."""
    h, w = img_a.shape[:2]
    fw, fh = w // 2, h // 2
    ga = cv2.cvtColor(cv2.resize(img_a, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(cv2.resize(img_b, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f_ab = cv2.resize(dis.calc(ga, gb, None), (w, h), interpolation=cv2.INTER_LINEAR) * 2.0
    f_ba = cv2.resize(dis.calc(gb, ga, None), (w, h), interpolation=cv2.INTER_LINEAR) * 2.0

    yy, xx = np.indices((h, w), dtype=np.float32)
    wa = cv2.remap(img_a, xx + 0.5 * f_ba[:, :, 0], yy + 0.5 * f_ba[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wb = cv2.remap(img_b, xx + 0.5 * f_ab[:, :, 0], yy + 0.5 * f_ab[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.clip(0.5 * wa.astype(np.float32) + 0.5 * wb.astype(np.float32), 0, 255).astype(np.uint8)


def match_neighbor_color_and_grain(target_bgr: np.ndarray, anchor_a: np.ndarray, anchor_b: np.ndarray, seed: int) -> np.ndarray:
    """Align low-frequency ambient luminance/tint envelope to locked neighboring keyframes + add subtle film grain."""
    tf = target_bgr.astype(np.float32)
    ref = 0.5 * (anchor_a.astype(np.float32) + anchor_b.astype(np.float32))
    env_t = cv2.GaussianBlur(tf, (0, 0), sigmaX=56.0)
    env_r = cv2.GaussianBlur(ref, (0, 0), sigmaX=56.0)
    aligned = np.clip(tf + (env_r - env_t) * 0.24, 0.0, 255.0)
    rng = np.random.default_rng(seed)
    grain = rng.normal(0.0, 255.0 * 0.012, size=aligned.shape).astype(np.float32)
    return np.clip(aligned + grain, 0.0, 255.0).astype(np.uint8)


def slice_2x2_to_1080p(grid_path: Path, target_w: int = 1920, target_h: int = 1080) -> List[np.ndarray]:
    g = safe_imread_bgr(grid_path)
    h, w = g.shape[:2]
    quads = [g[:h // 2, :w // 2], g[:h // 2, w // 2:], g[h // 2:, :w // 2], g[h // 2:, w // 2:]]
    return [cv2.resize(q, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4) for q in quads]


def interpolate_shot_to_24fps(
    shot_id: str,
    pipeline_cfg: dict,
    shots_cfg: dict,
    mode: str = "wind_dive",
    cache_dir: Path = Path("work/inbetween_24fps"),
) -> Dict[str, int]:
    shots_list = shots_cfg["shots"]
    shot_idx = next(i for i, s in enumerate(shots_list) if s["id"] == shot_id)
    shot_cfg = shots_list[shot_idx]
    pt_set = {int(x) for x in shot_cfg.get("passthrough_frames", [])}

    shots_root = resolve_path(pipeline_cfg["paths"]["shots_work_dir"])
    shot_dir = shots_root / shot_id
    post_12_paths = sorted((shot_dir / "post_12fps").glob("frame_*.png"))
    orig_24_paths = sorted((shot_dir / "orig_24fps").glob("frame_*.png"))
    if not post_12_paths:
        raise RuntimeError(f"{shot_id} has no post_12fps frames. Run `python pipeline.py stage4` first.")

    target_w = int(pipeline_cfg["project"]["target_width"])
    target_h = int(pipeline_cfg["project"]["target_height"])
    api_cfg = pipeline_cfg["api"]["gemini_rest"]
    img_model = api_cfg.get("image_model", "gemini-nano-banana-3")
    base_url = api_cfg.get("base_url", "https://generativelanguage.googleapis.com/v1beta")
    api_key_env = api_cfg.get("api_key_env", "GEMINI_API_KEY")
    keychain_service = api_cfg.get("keychain_service")

    char_6view = resolve_path(pipeline_cfg["paths"]["char_6view"])
    views_dir = resolve_path(pipeline_cfg["paths"]["views_dir"])
    extra_refs = [char_6view] if char_6view.exists() else []
    for rv in shot_cfg.get("ref_views", [])[:1]:
        rv_p = views_dir / rv
        if rv_p.exists():
            extra_refs.append(rv_p)

    # Load 12fps post-processed keyframes + lookahead first frame of next shot if same scene continuity desired
    k_frames = [safe_imread_bgr(p) for p in post_12_paths]
    next_shot_first = k_frames[-1]
    if shot_idx + 1 < len(shots_list):
        next_dir = shots_root / shots_list[shot_idx + 1]["id"] / "post_12fps" / "frame_0000.png"
        if next_dir.exists():
            next_shot_first = safe_imread_bgr(next_dir)

    n12 = len(k_frames)
    post_24_dir = shot_dir / "post_24fps"
    post_24_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Initialize even 24fps slots (2*k) directly from locked post_12fps keyframes
    out_24: List[np.ndarray] = [None] * (n12 * 2)  # type: ignore
    for k in range(n12):
        if k in pt_set and (2 * k + 1) < len(orig_24_paths):
            out_24[2 * k] = k_frames[k]
            out_24[2 * k + 1] = safe_imread_bgr(orig_24_paths[2 * k + 1])
        else:
            out_24[2 * k] = k_frames[k]

    # Group active odd slots into pairs (2 in-betweens per 2x2 grid!)
    odd_indices = [k for k in range(n12) if k not in pt_set]
    grids_called = 0
    style_rule = MODE_DIRECTIVES.get(mode, MODE_DIRECTIVES["wind_dive"])

    for pair_pos in range(0, len(odd_indices), 2):
        k0 = odd_indices[pair_pos]
        k1 = odd_indices[pair_pos + 1] if (pair_pos + 1 < len(odd_indices)) else k0

        anchor_0 = k_frames[k0]
        anchor_0_next = k_frames[k0 + 1] if (k0 + 1 < n12) else next_shot_first
        mid_0 = optical_flow_midpoint(anchor_0, anchor_0_next)

        anchor_1 = k_frames[k1]
        anchor_1_next = k_frames[k1 + 1] if (k1 + 1 < n12) else next_shot_first
        mid_1 = optical_flow_midpoint(anchor_1, anchor_1_next)

        panels_720 = [
            cv2.resize(im, (1280, 720), interpolation=cv2.INTER_AREA)
            for im in (anchor_0, mid_0, anchor_1, mid_1)
        ]
        grid_in = np.vstack([np.hstack([panels_720[0], panels_720[1]]), np.hstack([panels_720[2], panels_720[3]])])
        gin_p = cache_dir / f"{shot_id}_ib_{pair_pos // 2:02d}_in.png"
        next_p = cache_dir / f"{shot_id}_ib_{pair_pos // 2:02d}_next.jpg"
        gout_p = cache_dir / f"{shot_id}_ib_{pair_pos // 2:02d}_out.jpg"
        cv2.imwrite(str(gin_p), grid_in)
        cv2.imwrite(str(next_p), anchor_1_next, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        prompt = (
            "You are a master 2D Japanese TV anime sakuga in-between (Douga / Nakawari) key-animator.\n\n"
            "Image 1 is a seamless 2x2 16:9 anime sequence:\n"
            "- Top-Left (TL): LOCKED finalized keyframe T0 — keep 100% pixel-identical!\n"
            "- Top-Right (TR): Rough optical-flow 50% midpoint guide for T0.5 (between TL and BL) — REDRAW CLEANLY!\n"
            "- Bottom-Left (BL): LOCKED finalized keyframe T1 — keep 100% pixel-identical!\n"
            "- Bottom-Right (BR): Rough optical-flow 50% midpoint guide for T1.5 (between BL and Image 2) — REDRAW CLEANLY!\n"
            "Image 2 is the LOCKED finalized next keyframe T2 immediately following BR.\n\n"
            "STRICT IN-BETWEENING RULES:\n"
            "- LOCK TL & BL: Do NOT alter Top-Left or Bottom-Left.\n"
            f"{style_rule}\n"
            "- Match exact lineart weight, ambient shadow palette, and background sky/clouds of TL, BL, and Image 2.\n"
            "- Output a seamless 2x2 16:9 image with ZERO borders, ZERO grid lines, and ZERO text."
        )
        print(f">>> [{shot_id} 24fps In-Between Grid {pair_pos // 2 + 1}] Redrawing odd 24f #{2*k0+1} & #{2*k1+1}...", flush=True)
        _generate_with_resilience(
            prompt=prompt,
            image_paths=[gin_p, next_p] + extra_refs,
            out_path=gout_p,
            primary_model=img_model,
            base_url=base_url,
            api_key_env=api_key_env,
            keychain_service=keychain_service,
        )
        grids_called += 1
        q_panels = slice_2x2_to_1080p(gout_p, target_w=target_w, target_h=target_h)
        out_24[2 * k0 + 1] = match_neighbor_color_and_grain(q_panels[1], anchor_0, anchor_0_next, seed=5000 + 2 * k0 + 1)
        if k1 != k0:
            out_24[2 * k1 + 1] = match_neighbor_color_and_grain(q_panels[3], anchor_1, anchor_1_next, seed=5000 + 2 * k1 + 1)

    for idx24, frm in enumerate(out_24):
        cv2.imwrite(str(post_24_dir / f"frame_{idx24:04d}.png"), frm)

    return {"shot_id": shot_id, "total_24fps_frames": len(out_24), "grids_generated": grids_called}


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-Anchor Single-Canvas 24fps (1-on-1) Sakuga In-Betweening CLI")
    parser.add_argument("--pipeline-cfg", default="config/pipeline.yaml")
    parser.add_argument("--shots-cfg", default="config/shots.yaml")
    parser.add_argument("--shots", nargs="+", required=True, help="One or more shot IDs to upgrade to native 24fps (e.g. shot_10 shot_11)")
    parser.add_argument("--mode", choices=["wind_dive", "closeup_hands", "gentle_breeze"], default="wind_dive")
    parser.add_argument("--cache-dir", default="work/inbetween_24fps", help="Directory for intermediate 2x2 grids")
    parser.add_argument("--preview-out", default=None, help="Optional standalone preview MP4 path for the selected shots")
    parser.add_argument("--remux-master", action="store_true", help="Re-encode full master final & compare MP4s after interpolation")
    args = parser.parse_args()

    p_cfg = load_yaml(args.pipeline_cfg)
    s_cfg = load_yaml(args.shots_cfg)
    cdir = resolve_path(args.cache_dir)

    summaries = []
    for sid in args.shots:
        summaries.append(interpolate_shot_to_24fps(sid, p_cfg, s_cfg, mode=args.mode, cache_dir=cdir))

    render_res = {}
    if args.preview_out:
        comp_out = str(Path(args.preview_out).with_name(Path(args.preview_out).stem + "_compare.mp4"))
        render_res["standalone_preview"] = encode_final_and_compare_videos(
            p_cfg, s_cfg, native24_passthrough_shots="ALL", only_shots=args.shots,
            out_final_override=args.preview_out, out_compare_override=comp_out,
        )
    if args.remux_master:
        render_res["master_remux"] = encode_final_and_compare_videos(
            p_cfg, s_cfg, native24_passthrough_shots="ALL"
        )

    print(json.dumps({"interpolated": summaries, "renders": render_res}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
