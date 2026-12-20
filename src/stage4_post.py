"""Stage 4: Pure CPU 'Anime Photography' post-processing, zero-temp-disk FFmpeg rawvideo pipe encoding, and run report."""

import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import cv2
import numpy as np

from .utils import get_ffmpeg_binaries, load_state, load_yaml, resolve_path, safe_imread_bgr, save_state


def _build_text_exclusion_mask(h: int, w: int, bottom_ratio: float = 0.22) -> np.ndarray:
    """Return feathered float32 weight mask (1.0 = valid original scene, 0.0 = original staff credits / subtitle zone)."""
    mask = np.ones((h, w), dtype=np.float32)
    sub_y = int(h * (1.0 - bottom_ratio * 0.55))
    mask[sub_y:, :] = 0.0
    mask[int(h * 0.62):, :int(w * 0.30)] = 0.0
    mask[:int(h * 0.30), int(w * 0.74):] = 0.0
    mask[int(h * 0.68):, int(w * 0.70):] = 0.0
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=24.0, sigmaY=24.0)
    return np.clip(mask, 0.0, 1.0)


def _clean_orig_without_text(orig_f32: np.ndarray, gen_f32: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Replace original text-bearing zone smoothly with text-free generated background before extracting light/fog fields."""
    w3 = valid_mask[:, :, None]
    return orig_f32 * w3 + gen_f32 * (1.0 - w3)


def align_ambient_and_fog(
    gen_bgr: np.ndarray,
    orig_bgr: np.ndarray,
    valid_mask: np.ndarray,
    ambient_blend: float = 0.15,
    blur_sigma: float = 48.0,
    fog_overlay_strength: float = 0.0,
) -> np.ndarray:
    """Align ambient color temperature, shadow tint, and luminance envelope; optionally blend cloud mist veil."""
    gen_f = gen_bgr.astype(np.float32) / 255.0
    orig_f = orig_bgr.astype(np.float32) / 255.0

    clean_orig_f = _clean_orig_without_text(orig_f, gen_f, valid_mask)
    env_gen = cv2.GaussianBlur(gen_f, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    env_orig = cv2.GaussianBlur(clean_orig_f, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)

    luma_gen = 0.114 * gen_f[:, :, 0] + 0.587 * gen_f[:, :, 1] + 0.299 * gen_f[:, :, 2]
    shadow_mid_weight = np.clip(1.15 - 0.35 * luma_gen, 0.65, 1.15)[:, :, None]

    delta_env = (env_orig - env_gen) * float(ambient_blend) * shadow_mid_weight
    ratio_env = np.clip((env_orig + 0.08) / (env_gen + 0.08), 0.78, 1.22)
    mult_mix = 1.0 + (ratio_env - 1.0) * (float(ambient_blend) * 0.65)

    aligned = np.clip(gen_f * mult_mix + delta_env, 0.0, 1.0)

    if fog_overlay_strength > 1e-3:
        fog_field = cv2.GaussianBlur(clean_orig_f, (0, 0), sigmaX=22.0, sigmaY=22.0)
        fog_luma = 0.114 * fog_field[:, :, 0] + 0.587 * fog_field[:, :, 1] + 0.299 * fog_field[:, :, 2]
        fog_alpha = np.clip((fog_luma - 0.38) / 0.55, 0.0, 1.0)[:, :, None] * float(fog_overlay_strength)
        aligned = aligned * (1.0 - fog_alpha) + fog_field * fog_alpha

    return (np.clip(aligned, 0.0, 1.0) * 255.0).astype(np.uint8)


def apply_optical_flow_motion_blur(
    img_bgr: np.ndarray,
    orig24_a: np.ndarray,
    orig24_b: np.ndarray,
    motion_weight: float = 0.35,
) -> np.ndarray:
    """Compute CPU DISOpticalFlow on orig_24fps pair and apply 7-tap directional vector motion blur."""
    if motion_weight <= 0.02:
        return img_bgr

    h, w = img_bgr.shape[:2]
    fw, fh = w // 2, h // 2
    g_a = cv2.cvtColor(cv2.resize(orig24_a, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g_b = cv2.cvtColor(cv2.resize(orig24_b, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow_half = dis.calc(g_a, g_b, None)

    flow_half = cv2.GaussianBlur(flow_half, (0, 0), sigmaX=3.0)
    flow_full = cv2.resize(flow_half, (w, h), interpolation=cv2.INTER_LINEAR) * 2.0

    mag = np.linalg.norm(flow_full, axis=2)
    eff_scale = np.clip((mag - 3.5) / np.maximum(mag, 1e-4), 0.0, 1.0) * float(motion_weight) * 0.55
    max_disp = 14.0
    vx = flow_full[:, :, 0] * eff_scale
    vy = flow_full[:, :, 1] * eff_scale
    v_norm = np.hypot(vx, vy)
    clamp_factor = np.where(v_norm > max_disp, max_disp / np.maximum(v_norm, 1e-4), 1.0)
    vx *= clamp_factor
    vy *= clamp_factor

    if float(np.max(np.hypot(vx, vy))) < 0.6:
        return img_bgr

    grid_y, grid_x = np.mgrid[0:h, 0:w].astype(np.float32)
    acc = np.zeros_like(img_bgr, dtype=np.float32)
    taps = np.linspace(-0.5, 0.5, 7, dtype=np.float32)
    weights = np.array([0.08, 0.14, 0.20, 0.16, 0.20, 0.14, 0.08], dtype=np.float32)
    weights /= weights.sum()

    src_f = img_bgr.astype(np.float32)
    for t, wt in zip(taps, weights):
        map_x = grid_x + vx * float(t)
        map_y = grid_y + vy * float(t)
        sampled = cv2.remap(
            src_f,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        acc += sampled * float(wt)

    return np.clip(acc, 0.0, 255.0).astype(np.uint8)


def apply_bloom_and_grain(
    img_bgr: np.ndarray,
    top_percentile: float = 85.0,
    bloom_sigma: float = 28.0,
    bloom_opacity: float = 0.17,
    grain_strength: float = 0.022,
    seed: int = 42,
) -> np.ndarray:
    """Apply 2010s TV anime highlight Screen bloom (top 15%) and subtle photography film grain."""
    img_f = img_bgr.astype(np.float32) / 255.0
    luma = 0.114 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.299 * img_f[:, :, 2]
    thresh = float(np.percentile(luma, top_percentile))
    thresh = max(0.55, min(0.92, thresh))

    highlight_mask = np.clip((luma - thresh) / max(1e-3, 1.0 - thresh), 0.0, 1.0)[:, :, None]
    highlights = img_f * highlight_mask
    bloom = cv2.GaussianBlur(highlights, (0, 0), sigmaX=bloom_sigma, sigmaY=bloom_sigma)

    screened = 1.0 - (1.0 - img_f) * (1.0 - np.clip(bloom * float(bloom_opacity), 0.0, 1.0))

    if grain_strength > 1e-4:
        rng = np.random.default_rng(seed)
        h, w = img_f.shape[:2]
        noise_half = rng.standard_normal((h // 2, w // 2), dtype=np.float32)
        noise = cv2.resize(noise_half, (w, h), interpolation=cv2.INTER_LINEAR)
        midtone_mask = (4.0 * luma * (1.0 - luma * 0.75))[:, :, None]
        screened = screened + noise[:, :, None] * float(grain_strength) * np.clip(midtone_mask, 0.25, 1.0)

    return (np.clip(screened, 0.0, 1.0) * 255.0).astype(np.uint8)


def temporal_deflicker_shot(frames_bgr: List[np.ndarray], window: int = 3, strength: float = 0.45) -> List[np.ndarray]:
    """Smooth subtle frame-to-frame luminance fluctuations within a single shot."""
    if len(frames_bgr) <= 2 or strength <= 1e-3:
        return frames_bgr

    means = []
    for f in frames_bgr:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        means.append(float(np.mean(g)) + 1e-3)

    radius = max(1, window // 2)
    out: List[np.ndarray] = []
    for i, f in enumerate(frames_bgr):
        lo = max(0, i - radius)
        hi = min(len(frames_bgr), i + radius + 1)
        target_mean = float(np.mean(means[lo:hi]))
        gain = 1.0 + ((target_mean / means[i]) - 1.0) * float(strength)
        gain = max(0.93, min(1.07, gain))
        adjusted = np.clip(f.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
        out.append(adjusted)
    return out


def pipe_encode_mp4(
    ffmpeg_bin: str,
    frames_iter: Iterable[np.ndarray],
    out_mp4: Path,
    fps: int = 24,
    width: int = 1920,
    height: int = 1080,
    audio_path: Optional[Path] = None,
    audio_ss: Optional[float] = None,
    audio_t: Optional[float] = None,
    max_frames: Optional[int] = None,
) -> int:
    """Zero-temp-disk rawvideo bgr24 stdin pipe encoder (prevents $TMPDIR exhaustion on low-space disks)."""
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if out_mp4.exists():
        out_mp4.unlink()

    cmd = [
        ffmpeg_bin, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
    ]
    has_audio = audio_path is not None and Path(audio_path).exists()
    if has_audio:
        if audio_ss is not None and audio_t is not None:
            cmd += ["-ss", f"{audio_ss:.6f}", "-t", f"{audio_t:.6f}", "-i", str(audio_path), "-c:a", "aac", "-b:a", "192k"]
        else:
            cmd += ["-i", str(audio_path), "-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd += ["-map", "0:v:0", "-map", "1:a:0"]

    if max_frames is not None:
        cmd += ["-frames:v", str(max_frames)]

    cmd += [
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-r", str(fps),
        "-movflags", "+faststart",
        str(out_mp4),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    written = 0
    assert proc.stdin is not None
    assert proc.stderr is not None
    for frm in frames_iter:
        if max_frames is not None and written >= max_frames:
            break
        if frm.shape[1] != width or frm.shape[0] != height:
            frm = cv2.resize(frm, (width, height), interpolation=cv2.INTER_AREA)
        proc.stdin.write(frm.tobytes())
        written += 1
    proc.stdin.close()
    err = proc.stderr.read()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg pipe encode failed ({ret}): {err.decode('utf-8', errors='replace')[-500:]}")
    return written


def process_all_shots_post(
    pipeline_cfg: Dict[str, Any],
    shots_cfg: Dict[str, Any],
    skip_existing: bool = True,
) -> Dict[str, int]:
    paths = pipeline_cfg["paths"]
    post_cfg = pipeline_cfg["postprocess"]
    shots_root = resolve_path(paths["shots_work_dir"])
    target_w = int(pipeline_cfg["project"]["target_width"])
    target_h = int(pipeline_cfg["project"]["target_height"])
    stride = max(1, int(pipeline_cfg["project"]["native_fps"]) // int(pipeline_cfg["project"]["work_fps"]))

    valid_mask = _build_text_exclusion_mask(
        target_h, target_w, bottom_ratio=float(post_cfg.get("text_safe_bottom_ratio", 0.22))
    )

    counts: Dict[str, int] = {}
    global_seed = 1000

    for shot in shots_cfg["shots"]:
        sid = shot["id"]
        is_passthrough = (shot.get("mode") == "passthrough")
        passthrough_set = {int(x) for x in shot.get("passthrough_frames", [])}
        s_post = shot.get("postprocess", {})
        shot_dir = shots_root / sid

        orig_12_paths = sorted((shot_dir / "orig_12fps").glob("frame_*.png"))
        orig_24_paths = sorted((shot_dir / "orig_24fps").glob("frame_*.png"))
        gen_12_dir = shot_dir / "gen_12fps"
        post_12_dir = shot_dir / "post_12fps"
        post_12_dir.mkdir(parents=True, exist_ok=True)

        existing_post = sorted(post_12_dir.glob("frame_*.png"))
        if skip_existing and len(existing_post) == len(orig_12_paths) and len(existing_post) > 0:
            gen_files = sorted(gen_12_dir.glob("frame_*.png"))
            newest_gen = max((p.stat().st_mtime for p in gen_files), default=0.0)
            oldest_post = min((p.stat().st_mtime for p in existing_post), default=0.0)
            if oldest_post >= newest_gen - 1.0:
                global_seed += 100
                counts[sid] = len(orig_12_paths)
                continue

        if is_passthrough:
            for idx in range(len(orig_12_paths)):
                gen_p = gen_12_dir / f"frame_{idx:04d}.png"
                src_p = gen_p if gen_p.exists() else orig_12_paths[idx]
                shutil.copy2(src_p, post_12_dir / f"frame_{idx:04d}.png")
            global_seed += 100
            counts[sid] = len(orig_12_paths)
            continue

        ambient_blend = float(s_post.get("ambient_blend", post_cfg.get("ambient_blend_default", 0.15)))
        fog_strength = float(s_post.get("fog_overlay_strength", 0.0))
        motion_weight = float(s_post.get("motion_blur_weight", 0.30))

        intermediate_frames: List[np.ndarray] = []
        raw_passthrough_map: Dict[int, np.ndarray] = {}
        for idx, orig_p in enumerate(orig_12_paths):
            gen_p = gen_12_dir / f"frame_{idx:04d}.png"
            if not gen_p.exists():
                raise FileNotFoundError(f"Missing generated frame {gen_p} for Stage 4!")

            orig_img = safe_imread_bgr(orig_p)
            gen_img = safe_imread_bgr(gen_p)
            if gen_img.shape[1] != target_w or gen_img.shape[0] != target_h:
                gen_img = cv2.resize(gen_img, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

            if idx in passthrough_set:
                raw_passthrough_map[idx] = gen_img
                intermediate_frames.append(gen_img)
                continue

            staged = align_ambient_and_fog(
                gen_img,
                orig_img,
                valid_mask=valid_mask,
                ambient_blend=ambient_blend,
                blur_sigma=float(post_cfg.get("ambient_blur_sigma", 48.0)),
                fog_overlay_strength=fog_strength,
            )

            i24_a = min(len(orig_24_paths) - 1, idx * stride)
            i24_b = min(len(orig_24_paths) - 1, idx * stride + 1)
            if i24_b > i24_a:
                f24_a = safe_imread_bgr(orig_24_paths[i24_a])
                f24_b = safe_imread_bgr(orig_24_paths[i24_b])
                staged = apply_optical_flow_motion_blur(staged, f24_a, f24_b, motion_weight=motion_weight)

            intermediate_frames.append(staged)

        deflickered = temporal_deflicker_shot(
            intermediate_frames,
            window=int(post_cfg.get("deflicker_window", 3)),
            strength=float(post_cfg.get("deflicker_strength", 0.45)),
        )

        for idx, frame_df in enumerate(deflickered):
            if idx in raw_passthrough_map:
                final_frame = raw_passthrough_map[idx]
            else:
                final_frame = apply_bloom_and_grain(
                    frame_df,
                    top_percentile=float(post_cfg.get("bloom_top_percentile", 85.0)),
                    bloom_sigma=float(post_cfg.get("bloom_blur_sigma", 28.0)),
                    bloom_opacity=float(post_cfg.get("bloom_opacity", 0.17)),
                    grain_strength=float(post_cfg.get("film_grain_strength", 0.022)),
                    seed=global_seed + idx,
                )
            cv2.imwrite(str(post_12_dir / f"frame_{idx:04d}.png"), final_frame)
        global_seed += 100
        counts[sid] = len(deflickered)

    return counts


def _compose_compare_slate(
    orig_24_bgr: np.ndarray,
    gen_post_bgr: np.ndarray,
    shot_id: str,
    local_12_idx: int,
    global_24_idx: int,
    native_fps: int = 24,
) -> np.ndarray:
    """Create a 1920x1080 side-by-side comparison frame showing full uncropped 16:9 ORIG vs GEN + HUD."""
    slate = np.full((1080, 1920, 3), 18, dtype=np.uint8)
    pw, ph = 944, 531
    y0 = (1080 - ph) // 2
    x_left = 12
    x_right = 1920 - 12 - pw

    orig_small = cv2.resize(orig_24_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    gen_small = cv2.resize(gen_post_bgr, (pw, ph), interpolation=cv2.INTER_AREA)

    slate[y0:y0 + ph, x_left:x_left + pw] = orig_small
    slate[y0:y0 + ph, x_right:x_right + pw] = gen_small

    cv2.rectangle(slate, (x_left - 1, y0 - 1), (x_left + pw, y0 + ph), (90, 90, 95), 1)
    cv2.rectangle(slate, (x_right - 1, y0 - 1), (x_right + pw, y0 + ph), (70, 180, 120), 1)

    t_sec = global_24_idx / float(native_fps)
    cv2.putText(
        slate,
        "ORIG (Source 1080p)",
        (x_left + 12, y0 - 18),
        cv2.FONT_HERSHEY_DUPLEX,
        0.85,
        (210, 210, 220),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        slate,
        "GEN (2x2 Grid Replace + CPU Anime Post)",
        (x_right + 12, y0 - 18),
        cv2.FONT_HERSHEY_DUPLEX,
        0.85,
        (110, 235, 160),
        2,
        cv2.LINE_AA,
    )
    hud = f"Shot: {shot_id}   |   12fps Work Frame: #{local_12_idx:03d}   |   24fps Master Frame: #{global_24_idx:04d}   |   Time: {t_sec:05.2f}s"
    cv2.putText(
        slate,
        hud,
        (40, y0 + ph + 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (235, 235, 240),
        2,
        cv2.LINE_AA,
    )
    return slate


def encode_final_and_compare_videos(
    pipeline_cfg: Dict[str, Any],
    shots_cfg: Dict[str, Any],
    native24_passthrough_shots: Any = None,
    only_shots: Any = None,
    out_final_override: Any = None,
    out_compare_override: Any = None,
) -> Dict[str, Any]:
    """Encode 24fps final and side-by-side compare MP4s via zero-temp-disk rawvideo pipes."""
    from .stage0_prep import _cpu_inpaint_corner_text

    ffmpeg_bin, _ = get_ffmpeg_binaries()
    paths = pipeline_cfg["paths"]
    shots_root = resolve_path(paths["shots_work_dir"])
    audio_path = resolve_path(paths["audio_file"])
    out_final = resolve_path(out_final_override) if out_final_override else resolve_path(paths["output_final"])
    out_compare = resolve_path(out_compare_override) if out_compare_override else resolve_path(paths["output_compare"])

    target_w = int(pipeline_cfg["project"]["target_width"])
    target_h = int(pipeline_cfg["project"]["target_height"])
    native_fps = int(pipeline_cfg["project"]["native_fps"])
    work_fps = int(pipeline_cfg["project"]["work_fps"])
    stride = max(1, native_fps // work_fps)

    if native24_passthrough_shots == "ALL":
        native24_set = {s["id"] for s in shots_cfg["shots"]}
    elif native24_passthrough_shots:
        native24_set = set(native24_passthrough_shots)
    else:
        native24_set = set()

    only_set = set(only_shots) if only_shots else None

    final_frames: List[np.ndarray] = []
    comp_frames: List[np.ndarray] = []
    clip_start_sec: Optional[float] = None
    native24_frames_used = 0

    for shot in shots_cfg["shots"]:
        sid = shot["id"]
        if only_set is not None and sid not in only_set:
            continue

        if clip_start_sec is None:
            clip_start_sec = float(shot["start_sec"])

        is_passthrough_shot = (shot.get("mode") == "passthrough")
        passthrough_set = {int(x) for x in shot.get("passthrough_frames", [])}
        erase_zone = str(shot.get("passthrough_erase_text_zone", "none"))
        use_native24_here = (sid in native24_set)

        shot_dir = shots_root / sid
        post_frames = sorted((shot_dir / "post_12fps").glob("frame_*.png"))
        post_24_frames = sorted((shot_dir / "post_24fps").glob("frame_*.png"))
        orig_24_frames = sorted((shot_dir / "orig_24fps").glob("frame_*.png"))
        has_full_post24 = (len(post_24_frames) == len(orig_24_frames) and len(post_24_frames) > 0)
        base_global_24 = int(round(float(shot["start_sec"]) * native_fps))

        for idx12, post_p in enumerate(post_frames):
            is_char_free = is_passthrough_shot or (idx12 in passthrough_set)
            gen_post_12 = None if (has_full_post24 or (use_native24_here and is_char_free)) else safe_imread_bgr(post_p)

            for rep in range(stride):
                local_24 = min(len(orig_24_frames) - 1, idx12 * stride + rep)
                orig_24 = safe_imread_bgr(orig_24_frames[local_24])
                true_global_24 = base_global_24 + idx12 * stride + rep

                if has_full_post24:
                    final_24_bgr = safe_imread_bgr(post_24_frames[local_24])
                    native24_frames_used += 1
                elif use_native24_here and is_char_free:
                    if (not is_passthrough_shot) and erase_zone in ("bottom_left", "bottom_right", "top_right"):
                        final_24_bgr = _cpu_inpaint_corner_text(orig_24.copy(), erase_zone)
                    else:
                        final_24_bgr = orig_24
                    native24_frames_used += 1
                else:
                    assert gen_post_12 is not None
                    final_24_bgr = gen_post_12

                final_frames.append(final_24_bgr)
                comp_frames.append(
                    _compose_compare_slate(
                        orig_24,
                        final_24_bgr,
                        shot_id=sid,
                        local_12_idx=idx12,
                        global_24_idx=true_global_24,
                        native_fps=native_fps,
                    )
                )

    seq_idx = len(final_frames)
    clip_dur = (seq_idx / float(native_fps)) if seq_idx > 0 else 0.0
    a_ss = clip_start_sec if (only_set is not None and clip_start_sec is not None) else None
    a_t = clip_dur if (only_set is not None and clip_start_sec is not None) else None

    pipe_encode_mp4(
        ffmpeg_bin, final_frames, out_final, fps=native_fps, width=target_w, height=target_h,
        audio_path=audio_path, audio_ss=a_ss, audio_t=a_t,
    )
    pipe_encode_mp4(
        ffmpeg_bin, comp_frames, out_compare, fps=native_fps, width=1920, height=1080,
        audio_path=audio_path, audio_ss=a_ss, audio_t=a_t,
    )

    return {
        "final_mp4": str(out_final),
        "compare_mp4": str(out_compare),
        "total_24fps_frames": seq_idx,
        "native24_passthrough_shots": sorted(native24_set),
        "native24_24fps_frames_used": native24_frames_used,
    }


def generate_run_report(
    pipeline_cfg: Dict[str, Any],
    shots_cfg: Dict[str, Any],
    state: Dict[str, Any],
    render_info: Dict[str, Any],
) -> Path:
    report_path = resolve_path(pipeline_cfg["paths"]["run_report"])
    metrics = state.get("metrics", {})
    ssim_records = metrics.get("anchor_ssim_records", [])
    ssim_vals = [float(r["ssim"]) for r in ssim_records if r.get("ssim") is not None]
    avg_ssim = (sum(ssim_vals) / len(ssim_vals)) if ssim_vals else 0.0
    min_ssim = min(ssim_vals) if ssim_vals else 0.0
    max_ssim = max(ssim_vals) if ssim_vals else 0.0
    cb_events = metrics.get("circuit_breaker_events", [])

    total_expected_batches = 0
    total_passed_batches = 0
    total_passthrough_frames = 0
    for shot in shots_cfg["shots"]:
        sid = shot["id"]
        s_state = state.get("shots", {}).get(sid, {})
        exp_b = int(s_state.get("expected_batches", 0))
        batches = s_state.get("batches", {})
        passed_cnt = sum(1 for b in batches.values() if b.get("status") in ("passed", "circuit_breaker_fallback"))
        total_expected_batches += exp_b
        total_passed_batches += passed_cnt
        if shot.get("mode") == "passthrough":
            total_passthrough_frames += int(s_state.get("count_12fps", 0))
        else:
            total_passthrough_frames += len(shot.get("passthrough_frames", []))

    rendered_24 = int(render_info.get("total_24fps_frames", render_info.get("total_extended_24fps_frames", 0)))
    rendered_sec = rendered_24 / float(pipeline_cfg["project"]["native_fps"])

    lines = [
        "# Nano Banana Dance · 二次元动画逐帧角色替换运行报告 (`run_report.md`)",
        "",
        "## 1. 成片交付清单",
        f"- **最终完整成片 (1080p 24fps + 原片音轨)**: `{pipeline_cfg['paths']['output_final']}`",
        f"- **左右分屏对比片 (ORIG vs GEN + HUD)**: `{pipeline_cfg['paths']['output_compare']}`",
        f"- **增量延长成片 / 对比片**: `{pipeline_cfg['paths'].get('output_incremental_final', 'output/extended_latest_final.mp4')}` / `{pipeline_cfg['paths'].get('output_incremental_compare', 'output/extended_latest_compare.mp4')}`",
        f"- **当前已合成连续总帧数**: `{rendered_24}` 帧 (`24fps`, 连续时长 `{rendered_sec:.2f}s`, 其中原生 `24fps` 一拍一帧数 `{render_info.get('native24_24fps_frames_used', 0)}`)",
        "- **技术红线核验**: 100% 采用「2D 生图 `2×2` 滑动窗口拼图 + VLM 布局/质检 + 纯 CPU OpenCV/NumPy/scikit-image/FFmpeg 后期合成」，零视频生成模型、零本地 GPU 依赖。",
        "",
        "## 2. 资源账单与质检指标统计",
        "| 指标项 | 统计值 | 说明 |",
        "| :--- | :--- | :--- |",
        f"| 全片总生图进度 (2×2 批次) | **{total_passed_batches} / {total_expected_batches}** | 剔除 {total_passthrough_frames} 帧无人物直通帧后共 {total_expected_batches} 批 |",
        f"| 生图 API 落盘调用次数 | **{metrics.get('image_gen_calls', 0)}** | 每次调用生成 1 张 `2560×1440` `2×2` 无缝四宫格 |",
        f"| 质检重摇次数 (Retries) | **{metrics.get('image_gen_retries', 0)}** | 未通过门禁 1 (SSIM) 或门禁 2 (VLM) 触发的重试 |",
        f"| 左上角锚点平均 SSIM | **{avg_ssim:.4f}** | 门禁阈值 `>= {pipeline_cfg['qc']['ssim_anchor_threshold']}` (范围 `{min_ssim:.4f} ~ {max_ssim:.4f}`, 共 {len(ssim_vals)} 次校验) |",
        "",
        "## 3. 镜头批处理明细",
        "| Shot ID | 时段 (s) | 12fps 总帧数 | 无人物直通帧 | 2×2 批次进度 | 挂载局部参考视角 | 状态 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for shot in shots_cfg["shots"]:
        sid = shot["id"]
        s_state = state.get("shots", {}).get(sid, {})
        cnt12 = int(s_state.get("count_12fps", 0))
        exp_b = int(s_state.get("expected_batches", 0))
        batches = s_state.get("batches", {})
        passed_cnt = sum(1 for b in batches.values() if b.get("status") in ("passed", "circuit_breaker_fallback"))
        is_pt_mode = (shot.get("mode") == "passthrough")
        pt_cnt = cnt12 if is_pt_mode else len(shot.get("passthrough_frames", []))
        refs = ", ".join(f"`{v}`" for v in shot.get("ref_views", [])) or "*(直通)*"
        if is_pt_mode or (exp_b > 0 and passed_cnt >= exp_b):
            st_label = "已完成"
        elif passed_cnt > 0:
            st_label = f"进行中 ({passed_cnt}/{exp_b})"
        else:
            st_label = "待生图"
        lines.append(
            f"| `{sid}` | `{shot['start_sec']:.2f}s ~ {shot['end_sec']:.2f}s` | "
            f"{cnt12} | {pt_cnt} | {passed_cnt}/{exp_b} | {refs} | {st_label} |"
        )

    lines += ["", "## 4. 熔断异常清单 (`manual_fix/`)"]
    if not cb_events:
        lines.append(f"- **0 批次触发 3 次熔断**：已完成的全部 {total_passed_batches} 个批次均通过双门禁质检。")
    else:
        for ev in cb_events:
            lines.append(
                f"- **`{ev['shot_id']}` Batch `{ev['batch_idx']}`** (涉及 12fps 帧 `{ev['affected_12fps_frames']}`): "
                f"已自动选取综合分最高的第 `{ev['selected_attempt']}` 版保证流水线贯通，备份位于 `{ev['manual_fix_dir']}`。"
            )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def run_stage4_preview(
    pipeline_cfg_path: str = "config/pipeline.yaml",
    shots_cfg_path: str = "config/shots.yaml",
) -> Dict[str, Any]:
    """Run Stage 4 CPU post-processing on all currently completed contiguous gen_12fps frames and pipe-encode preview MP4s."""
    pipeline_cfg = load_yaml(pipeline_cfg_path)
    shots_cfg = load_yaml(shots_cfg_path)
    ffmpeg_bin, _ = get_ffmpeg_binaries()
    paths = pipeline_cfg["paths"]
    post_cfg = pipeline_cfg["postprocess"]
    shots_root = resolve_path(paths["shots_work_dir"])

    target_w = int(pipeline_cfg["project"]["target_width"])
    target_h = int(pipeline_cfg["project"]["target_height"])
    native_fps = int(pipeline_cfg["project"]["native_fps"])
    work_fps = int(pipeline_cfg["project"]["work_fps"])
    stride = max(1, native_fps // work_fps)

    valid_mask = _build_text_exclusion_mask(
        target_h, target_w, bottom_ratio=float(post_cfg.get("text_safe_bottom_ratio", 0.22))
    )

    preview_counts: Dict[str, str] = {}
    final_frames: List[np.ndarray] = []
    comp_frames: List[np.ndarray] = []
    global_seed = 1000
    contiguous_active = True

    for shot in shots_cfg["shots"]:
        sid = shot["id"]
        is_passthrough = (shot.get("mode") == "passthrough")
        passthrough_set = {int(x) for x in shot.get("passthrough_frames", [])}
        s_post = shot.get("postprocess", {})
        shot_dir = shots_root / sid
        orig_12_paths = sorted((shot_dir / "orig_12fps").glob("frame_*.png"))
        orig_24_paths = sorted((shot_dir / "orig_24fps").glob("frame_*.png"))
        gen_12_dir = shot_dir / "gen_12fps"
        post_12_dir = shot_dir / "post_12fps"
        post_12_dir.mkdir(parents=True, exist_ok=True)

        ambient_blend = float(s_post.get("ambient_blend", post_cfg.get("ambient_blend_default", 0.15)))
        fog_strength = float(s_post.get("fog_overlay_strength", 0.0))
        motion_weight = float(s_post.get("motion_blur_weight", 0.30))

        all_gen_count = sum(1 for i in range(len(orig_12_paths)) if (gen_12_dir / f"frame_{i:04d}.png").exists())
        preview_counts[sid] = f"{all_gen_count}/{len(orig_12_paths)}"

        if not contiguous_active:
            global_seed += 100
            continue

        avail_indices: List[int] = []
        for idx in range(len(orig_12_paths)):
            if (gen_12_dir / f"frame_{idx:04d}.png").exists():
                avail_indices.append(idx)
            else:
                contiguous_active = False
                break

        if not avail_indices:
            contiguous_active = False
            global_seed += 100
            continue

        existing_post = sorted(post_12_dir.glob("frame_*.png"))
        cached_all = (
            len(existing_post) == len(avail_indices)
            and all((post_12_dir / f"frame_{idx:04d}.png").exists() for idx in avail_indices)
        )
        if not cached_all:
            if is_passthrough:
                for idx in avail_indices:
                    gen_p = gen_12_dir / f"frame_{idx:04d}.png"
                    src_p = gen_p if gen_p.exists() else orig_12_paths[idx]
                    shutil.copy2(src_p, post_12_dir / f"frame_{idx:04d}.png")
            else:
                intermediate_frames: List[np.ndarray] = []
                raw_passthrough_map: Dict[int, np.ndarray] = {}
                for idx in avail_indices:
                    orig_img = safe_imread_bgr(orig_12_paths[idx])
                    gen_img = safe_imread_bgr(gen_12_dir / f"frame_{idx:04d}.png")
                    if gen_img.shape[1] != target_w or gen_img.shape[0] != target_h:
                        gen_img = cv2.resize(gen_img, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

                    if idx in passthrough_set:
                        raw_passthrough_map[idx] = gen_img
                        intermediate_frames.append(gen_img)
                        continue

                    staged = align_ambient_and_fog(
                        gen_img,
                        orig_img,
                        valid_mask=valid_mask,
                        ambient_blend=ambient_blend,
                        blur_sigma=float(post_cfg.get("ambient_blur_sigma", 48.0)),
                        fog_overlay_strength=fog_strength,
                    )
                    i24_a = min(len(orig_24_paths) - 1, idx * stride)
                    i24_b = min(len(orig_24_paths) - 1, idx * stride + 1)
                    if i24_b > i24_a:
                        f24_a = safe_imread_bgr(orig_24_paths[i24_a])
                        f24_b = safe_imread_bgr(orig_24_paths[i24_b])
                        staged = apply_optical_flow_motion_blur(staged, f24_a, f24_b, motion_weight=motion_weight)
                    intermediate_frames.append(staged)

                deflickered = temporal_deflicker_shot(
                    intermediate_frames,
                    window=int(post_cfg.get("deflicker_window", 3)),
                    strength=float(post_cfg.get("deflicker_strength", 0.45)),
                )

                for pos, frame_df in enumerate(deflickered):
                    idx12 = avail_indices[pos]
                    if idx12 in raw_passthrough_map:
                        final_frame = raw_passthrough_map[idx12]
                    else:
                        final_frame = apply_bloom_and_grain(
                            frame_df,
                            top_percentile=float(post_cfg.get("bloom_top_percentile", 85.0)),
                            bloom_sigma=float(post_cfg.get("bloom_blur_sigma", 28.0)),
                            bloom_opacity=float(post_cfg.get("bloom_opacity", 0.17)),
                            grain_strength=float(post_cfg.get("film_grain_strength", 0.022)),
                            seed=global_seed + idx12,
                        )
                    cv2.imwrite(str(post_12_dir / f"frame_{idx12:04d}.png"), final_frame)

        shot_start_24 = int(round(float(shot["start_sec"]) * native_fps))
        for idx12 in avail_indices:
            post_p = post_12_dir / f"frame_{idx12:04d}.png"
            final_frame = safe_imread_bgr(post_p)
            for rep in range(stride):
                local_24 = min(len(orig_24_paths) - 1, idx12 * stride + rep)
                orig_24 = safe_imread_bgr(orig_24_paths[local_24])
                final_frames.append(final_frame)
                comp_frames.append(
                    _compose_compare_slate(
                        orig_24,
                        final_frame,
                        shot_id=sid,
                        local_12_idx=idx12,
                        global_24_idx=shot_start_24 + idx12 * stride + rep,
                        native_fps=native_fps,
                    )
                )

        global_seed += 100

    preview_final_mp4 = resolve_path(paths.get("output_incremental_final", "output/extended_latest_final.mp4"))
    preview_compare_mp4 = resolve_path(paths.get("output_incremental_compare", "output/extended_latest_compare.mp4"))
    audio_path = resolve_path(paths["audio_file"])
    out_seq_idx = len(final_frames)

    if out_seq_idx > 0:
        pipe_encode_mp4(
            ffmpeg_bin, final_frames, preview_final_mp4, fps=native_fps, width=target_w, height=target_h,
            audio_path=audio_path, audio_ss=0.0, audio_t=out_seq_idx / float(native_fps),
        )
        pipe_encode_mp4(
            ffmpeg_bin, comp_frames, preview_compare_mp4, fps=native_fps, width=1920, height=1080,
            audio_path=audio_path, audio_ss=0.0, audio_t=out_seq_idx / float(native_fps),
        )

    mvp_shots = [s for s in shots_cfg["shots"] if float(s["end_sec"]) <= 4.001]
    mvp_done = bool(mvp_shots) and all(
        preview_counts.get(s["id"], "0/1").split("/")[0] == preview_counts.get(s["id"], "0/1").split("/")[1]
        for s in mvp_shots
    )
    mvp_exported = False
    if mvp_done and out_seq_idx >= 96:
        mvp_final = resolve_path(paths.get("output_mvp_4s_final", "output/mvp_4s_final.mp4"))
        mvp_comp = resolve_path(paths.get("output_mvp_4s_compare", "output/mvp_4s_compare.mp4"))
        pipe_encode_mp4(
            ffmpeg_bin, final_frames[:96], mvp_final, fps=native_fps, width=target_w, height=target_h,
            audio_path=audio_path, audio_ss=0.0, audio_t=96.0 / float(native_fps),
        )
        pipe_encode_mp4(
            ffmpeg_bin, comp_frames[:96], mvp_comp, fps=native_fps, width=1920, height=1080,
            audio_path=audio_path, audio_ss=0.0, audio_t=96.0 / float(native_fps),
        )
        mvp_exported = True

    result = {
        "extended_final_mp4": str(preview_final_mp4),
        "extended_compare_mp4": str(preview_compare_mp4),
        "mvp_4s_exported": mvp_exported,
        "completed_12fps_frames_per_shot": preview_counts,
        "total_extended_24fps_frames": out_seq_idx,
        "extended_duration_sec": round(out_seq_idx / float(native_fps), 3),
    }
    state_path = resolve_path(paths["state_file"])
    if state_path.exists():
        state = load_state(state_path)
        report_path = generate_run_report(pipeline_cfg, shots_cfg, state, result)
        result["run_report"] = str(report_path)
    return result


def run_stage4(
    pipeline_cfg_path: str = "config/pipeline.yaml",
    shots_cfg_path: str = "config/shots.yaml",
    native24_passthrough_shots: Any = "ALL",
) -> Dict[str, Any]:
    pipeline_cfg = load_yaml(pipeline_cfg_path)
    shots_cfg = load_yaml(shots_cfg_path)
    state_path = resolve_path(pipeline_cfg["paths"]["state_file"])
    state = load_state(state_path)

    post_counts = process_all_shots_post(pipeline_cfg, shots_cfg)
    for sid in post_counts:
        state["shots"].setdefault(sid, {})["post_completed"] = True

    render_info = encode_final_and_compare_videos(
        pipeline_cfg,
        shots_cfg,
        native24_passthrough_shots=native24_passthrough_shots,
    )
    report_path = generate_run_report(pipeline_cfg, shots_cfg, state, render_info)
    render_info["run_report"] = str(report_path)
    render_info["post_frame_counts"] = post_counts

    state["stage4_completed"] = True
    state["render_info"] = render_info
    save_state(state_path, state)
    return render_info
