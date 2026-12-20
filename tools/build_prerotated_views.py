#!/usr/bin/env python3
"""Generate pre-rotated 3D reference views to eliminate upright/horizontal-pole orientation bias in 2D image models.

Outputs into `--views-dir` (default: `assets/views/`):
1. `ref_back_inverted_dive.png`  : 180-degree inverted head-down dorsal dive reference (for vertical ocean plunges).
2. `ref_top_vertical_down.png`   : Vertical nose-down top/foreshortened plunge reference.
3. `ref_staff_axis_roll.png`     : 5-panel monotonic clockwise dorsal roll (0 -> 30 -> 60 -> 95 -> 130 deg CW)
                                   pivoted around the inner-thigh central staff axis with counter-clockwise rotational
                                   inertia swirl on hair & coat hems.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import resolve_path, safe_imread_bgr


def build_inverted_back_dive(ref_back_bgr: np.ndarray, out_path: Path) -> None:
    """Rotate `ref_back.png` 180 degrees cleanly on pure white canvas for head-first vertical dives."""
    inv = cv2.rotate(ref_back_bgr, cv2.ROTATE_180)
    cv2.imwrite(str(out_path), inv)


def build_top_vertical_down(ref_top_bgr: np.ndarray, out_path: Path) -> None:
    """Orient `ref_top.png` so the staff/head axis points vertically downward toward the bottom edge."""
    h, w = ref_top_bgr.shape[:2]
    if w > h:
        vert = cv2.rotate(ref_top_bgr, cv2.ROTATE_90_CLOCKWISE)
    else:
        vert = ref_top_bgr.copy()
    cv2.imwrite(str(out_path), vert)


def build_staff_axis_monotonic_cw_roll(ref_back_bgr: np.ndarray, out_path: Path) -> None:
    """Build 5-panel strictly monotonic clockwise (0 -> 30 -> 60 -> 95 -> 130 deg CW) dorsal roll sheet
    pivoted around the inner-thigh staff axis with counter-clockwise radial trailing lag swirl."""
    gray = cv2.cvtColor(ref_back_bgr, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray < 250)
    if len(xs) == 0 or len(ys) == 0:
        raise RuntimeError("ref_back.png appears completely blank.")

    crop = ref_back_bgr[
        max(0, int(ys.min()) - 6):min(ref_back_bgr.shape[0], int(ys.max()) + 6),
        max(0, int(xs.min()) - 6):min(ref_back_bgr.shape[1], int(xs.max()) + 6),
    ].copy()
    ch, cw = crop.shape[:2]

    canvas_sz = 560
    cx, cy = canvas_sz // 2, canvas_sz // 2
    scale = (canvas_sz * 0.42) / max(ch, cw)
    nw, nh = int(cw * scale), int(ch * scale)
    rs = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

    def make_panel(cw_deg: float, swirl_strength: float) -> np.ndarray:
        base = np.full((canvas_sz, canvas_sz, 3), 255, dtype=np.uint8)
        # Pivot centered on inner-thigh / seat contact point along the Z-axis staff
        x0 = int(round(cx - nw * 0.50))
        y0 = int(round(cy - nh * 0.64))
        base[y0:y0 + nh, x0:x0 + nw] = rs
        if cw_deg > 0.5:
            yy, xx = np.indices((canvas_sz, canvas_sz), dtype=np.float32)
            dx, dy = xx - cx, yy - cy
            r = np.sqrt(dx * dx + dy * dy)
            theta = np.arctan2(dy, dx)
            rot_rad = math.radians(cw_deg) - swirl_strength * np.clip((r - 35.0) / 140.0, 0.0, 1.0)
            src_theta = theta - rot_rad
            map_x = (cx + r * np.cos(src_theta)).astype(np.float32)
            map_y = (cy + r * np.sin(src_theta)).astype(np.float32)
            return cv2.remap(
                base,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(255, 255, 255),
            )
        return base

    panels = [
        make_panel(0, 0.0),
        make_panel(30, 0.22),
        make_panel(60, 0.28),
        make_panel(95, 0.32),
        make_panel(130, 0.32),
    ]
    cv2.imwrite(str(out_path), np.hstack(panels))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate pre-rotated 3D dive & staff-axis roll reference views")
    parser.add_argument("--views-dir", default="assets/views", help="Directory containing Stage 0 sliced ref_*.png views")
    args = parser.parse_args()

    vdir = resolve_path(args.views_dir)
    ref_back_p = vdir / "ref_back.png"
    ref_top_p = vdir / "ref_top.png"
    if not ref_back_p.exists():
        raise SystemExit(f"Missing {ref_back_p}. Run `python pipeline.py stage0` first.")

    rb = safe_imread_bgr(ref_back_p)
    out_inv = vdir / "ref_back_inverted_dive.png"
    out_roll = vdir / "ref_staff_axis_roll.png"
    build_inverted_back_dive(rb, out_inv)
    build_staff_axis_monotonic_cw_roll(rb, out_roll)

    generated = [str(out_inv), str(out_roll)]
    if ref_top_p.exists():
        rt = safe_imread_bgr(ref_top_p)
        out_top = vdir / "ref_top_vertical_down.png"
        build_top_vertical_down(rt, out_top)
        generated.append(str(out_top))

    print(json.dumps({"generated_prerotated_views": generated}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
