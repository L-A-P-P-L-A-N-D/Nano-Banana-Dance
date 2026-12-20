"""Official Gemini REST image generation + VLM QC client with env var and macOS Keychain secret loading."""

import base64
import json
import mimetypes
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from .prompts import STAGE3_QC_PROMPT_TEMPLATE
from .stage2_grid import compute_shot_batches, prepare_batch_input
from .stage3_qc import record_attempt_and_decide
from .stage4_post import run_stage4, run_stage4_preview
from .utils import ensure_local_file, load_state, load_yaml, resolve_path, save_state

DEFAULT_KEYCHAIN_SERVICE = "AGY_ANIME_GEMINI_API_KEY"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


def load_gemini_api_key(
    env_name: str = "GEMINI_API_KEY",
    keychain_service: Optional[str] = None,
) -> str:
    """Load Gemini API key strictly in memory from environment variable or macOS Keychain (never logged)."""
    val = os.environ.get(env_name, "").strip()
    if val:
        return val

    svc = keychain_service or os.environ.get("AGY_KEYCHAIN_SERVICE", DEFAULT_KEYCHAIN_SERVICE)
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["security", "find-generic-password", "-a", os.environ.get("USER", ""), "-s", svc, "-w"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            if out:
                return out
        except Exception:
            pass

    raise RuntimeError(
        f"Gemini API key not found. Export ${env_name} or store it in macOS Keychain ('{svc}') via tools/secure_keychain_setup.py."
    )


def _encode_image_part(path: Path) -> Dict[str, Any]:
    p = ensure_local_file(Path(path))
    mime, _ = mimetypes.guess_type(str(p))
    if not mime:
        mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return {"inline_data": {"mime_type": mime, "data": b64}}


def _parse_retry_delay_sec(err_text: str) -> Optional[float]:
    m = re.search(r'"retryDelay"\s*:\s*"([0-9.]+)s"', err_text)
    if m:
        return float(m.group(1))
    return None


def generate_grid_via_gemini_rest(
    prompt: str,
    image_paths: List[Path],
    out_path: Path,
    model: str = "gemini-nano-banana-3",
    base_url: str = DEFAULT_GEMINI_BASE_URL,
    aspect_ratio: str = "16:9",
    image_size: str = "2K",
    timeout_sec: int = 240,
    api_key_env: str = "GEMINI_API_KEY",
    keychain_service: Optional[str] = None,
) -> Dict[str, Any]:
    """Call official Gemini generateContent API with [grid_in, 6view, local_views...] and save output image."""
    key = load_gemini_api_key(env_name=api_key_env, keychain_service=keychain_service)
    parts: List[Dict[str, Any]] = [_encode_image_part(Path(p)) for p in image_paths]
    parts.append({"text": prompt})

    gen_cfg: Dict[str, Any] = {
        "responseModalities": ["TEXT", "IMAGE"],
    }
    if any(k in model for k in ("banana-3", "banana-2", "banana-pro", "gemini-3")):
        gen_cfg["imageConfig"] = {"aspectRatio": aspect_ratio, "imageSize": image_size}
    else:
        gen_cfg["imageConfig"] = {"aspectRatio": aspect_ratio}

    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": gen_cfg,
    }
    body_bytes = json.dumps(payload).encode("utf-8")
    url = f"{base_url.rstrip('/')}/models/{model}:generateContent"

    req = urllib.request.Request(
        url,
        data=body_bytes,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": key,
        },
        method="POST",
    )

    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            resp_json = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        if key:
            err_body = err_body.replace(key, "[REDACTED]")
        raise RuntimeError(f"Gemini API HTTP {e.code}: {err_body}") from None
    except Exception as e:
        msg = str(e).replace(key, "[REDACTED]") if key else str(e)
        raise RuntimeError(f"Gemini API request error: {msg}") from None

    elapsed = round(time.time() - t0, 2)
    candidates = resp_json.get("candidates", [])
    if not candidates:
        raise RuntimeError(f"Gemini API returned no candidates: {json.dumps(resp_json)[:500]}")

    img_bytes: Optional[bytes] = None
    mime_out = "image/png"
    text_notes: List[str] = []
    for part in candidates[0].get("content", {}).get("parts", []):
        inline = part.get("inlineData") or part.get("inline_data")
        if inline and inline.get("data"):
            img_bytes = base64.b64decode(inline["data"])
            mime_out = inline.get("mimeType") or inline.get("mime_type") or "image/png"
        elif part.get("text"):
            text_notes.append(part["text"])

    if not img_bytes:
        raise RuntimeError(
            f"Gemini API returned no inline image (finishReason={candidates[0].get('finishReason')}): {' '.join(text_notes)[:400]}"
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(img_bytes)
    return {
        "out_path": str(out_path),
        "mime_type": mime_out,
        "bytes": len(img_bytes),
        "elapsed_sec": elapsed,
        "model": model,
        "usage": resp_json.get("usageMetadata", {}),
    }


def judge_grid_via_gemini_vlm(
    orig_ref_grid_path: Path,
    candidate_grid_path: Path,
    char_6view_path: Path,
    shot_notes: str = "",
    vlm_model: str = "gemini-3-flash-preview",
    base_url: str = DEFAULT_GEMINI_BASE_URL,
    api_key_env: str = "GEMINI_API_KEY",
    keychain_service: Optional[str] = None,
) -> Dict[str, Any]:
    """Run Stage 3 Gate 2 multimodal VLM semantic quality evaluation via official Gemini API."""
    key = load_gemini_api_key(env_name=api_key_env, keychain_service=keychain_service)
    prompt = (
        "Image 1 is the ORIGINAL 2x2 anime source grid. "
        "Image 2 is the GENERATED 2x2 candidate grid. "
        "Image 3 is the TARGET CHARACTER 6-view sheet.\n"
        f"Shot context: {shot_notes}\n"
        "IMPORTANT CONTEXT RULE: If a panel in Image 1 is a hands/arm/prop closeup (head cropped out of frame) or a tiny distant/cloud-veiled silhouette, evaluate identity_score based ONLY on the visible elements (gloves, sleeve, mechanical staff, or distant silhouette colors) and do NOT require full face or ears when the original framing itself crops them out.\n\n"
        + STAGE3_QC_PROMPT_TEMPLATE
    )
    parts = [
        _encode_image_part(orig_ref_grid_path),
        _encode_image_part(candidate_grid_path),
        _encode_image_part(char_6view_path),
        {"text": prompt},
    ]
    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    body_bytes = json.dumps(payload).encode("utf-8")

    last_err = ""
    fallback_chain = []
    for cand_m in [vlm_model, "gemini-2.5-flash", "gemini-2.5-pro"]:
        if cand_m and cand_m not in fallback_chain:
            fallback_chain.append(cand_m)

    for m in fallback_chain:
        url = f"{base_url.rstrip('/')}/models/{m}:generateContent"
        for backoff in [0, 8, 18, 30]:
            if backoff:
                time.sleep(backoff)
            try:
                req = urllib.request.Request(
                    url,
                    data=body_bytes,
                    headers={"Content-Type": "application/json", "x-goog-api-key": key},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=90) as resp:
                    rj = json.loads(resp.read().decode("utf-8"))
                txt = ""
                for p in rj.get("candidates", [{}])[0].get("content", {}).get("parts", []):
                    if p.get("text"):
                        txt += p["text"]
                txt = txt.strip()
                if txt.startswith("```"):
                    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S)
                parsed = json.loads(txt)
                if isinstance(parsed, list):
                    parsed = parsed[0] if (parsed and isinstance(parsed[0], dict)) else {}
                if not isinstance(parsed, dict):
                    raise ValueError(f"Unexpected VLM JSON type: {type(parsed)}")
                return parsed
            except Exception as e:
                last_err = str(e).replace(key, "[REDACTED]") if key else str(e)
    raise RuntimeError(f"VLM Gate 2 failed across fallback models: {last_err[:300]}")


def _generate_with_resilience(
    prompt: str,
    image_paths: List[Path],
    out_path: Path,
    primary_model: str = "gemini-nano-banana-3",
    base_url: str = DEFAULT_GEMINI_BASE_URL,
    api_key_env: str = "GEMINI_API_KEY",
    keychain_service: Optional[str] = None,
) -> Dict[str, Any]:
    """Handle transient 503/network blips and short RPM 429 waits; raise LONG_QUOTA_429 on long quota ceiling."""
    models_to_try = [primary_model]
    if primary_model != "gemini-3-pro-image":
        models_to_try.append("gemini-3-pro-image")

    for model in models_to_try:
        for net_try in range(8):
            try:
                return generate_grid_via_gemini_rest(
                    prompt=prompt,
                    image_paths=image_paths,
                    out_path=out_path,
                    model=model,
                    base_url=base_url,
                    aspect_ratio="16:9",
                    image_size="2K",
                    api_key_env=api_key_env,
                    keychain_service=keychain_service,
                )
            except Exception as e:
                msg = str(e)
                if "HTTP 402" in msg:
                    if net_try < 2:
                        print(f"[BILLING_SYNC] Waiting 10s for billing propagation (try {net_try+1}/2)...", flush=True)
                        time.sleep(10)
                        continue
                    raise RuntimeError(f"LONG_QUOTA_429: {msg}") from None
                if "HTTP 429" in msg:
                    delay = _parse_retry_delay_sec(msg)
                    if delay is not None and delay <= 120.0:
                        wait_s = delay + 3.0
                        print(f"[RATE_LIMIT] Short RPM 429 on {model}, sleeping {wait_s:.1f}s...", flush=True)
                        time.sleep(wait_s)
                        continue
                    raise RuntimeError(f"LONG_QUOTA_429: {msg}") from None
                if any(
                    code in msg
                    for code in (
                        "HTTP 503",
                        "HTTP 500",
                        "HTTP 502",
                        "HTTP 504",
                        "timed out",
                        "urlopen error",
                        "User location is not supported",
                    )
                ):
                    wait_s = min(30, 8 * (net_try + 1))
                    print(f"[TRANSIENT] {model} transient error (try {net_try+1}/8), sleeping {wait_s}s: {msg[:160]}", flush=True)
                    time.sleep(wait_s)
                    continue
                raise
    raise RuntimeError(f"All image models exhausted transient retries for {out_path.name}")


def run_continuous_api_batches(
    pipeline_cfg_path: str = "config/pipeline.yaml",
    shots_cfg_path: str = "config/shots.yaml",
    out_cache_dir: Optional[str] = None,
    max_batches: int = 999,
) -> Dict[str, Any]:
    """Run remaining Stage 2 + Stage 3 batches sequentially via Official Gemini API, with milestone & final Stage 4 synthesis."""
    pipeline_cfg = load_yaml(pipeline_cfg_path)
    shots_cfg = load_yaml(shots_cfg_path)
    api_cfg = pipeline_cfg["api"]["gemini_rest"]
    base_url = api_cfg.get("base_url", DEFAULT_GEMINI_BASE_URL)
    img_model = api_cfg.get("image_model", "gemini-nano-banana-3")
    vlm_model = api_cfg.get("vlm_model", "gemini-3-flash-preview")
    api_key_env = api_cfg.get("api_key_env", "GEMINI_API_KEY")
    keychain_service = api_cfg.get("keychain_service")
    max_retries = int(pipeline_cfg["qc"].get("max_retries", 3))

    state_path = resolve_path(pipeline_cfg["paths"]["state_file"])
    shots_root = resolve_path(pipeline_cfg["paths"]["shots_work_dir"])

    cache_dir = (
        Path(out_cache_dir)
        if out_cache_dir
        else resolve_path(pipeline_cfg["paths"].get("api_grids_dir", "work/api_grids"))
    )
    cache_dir.mkdir(parents=True, exist_ok=True)

    completed_this_run = 0
    quota_stopped = False
    quota_error_msg = ""
    milestone_shots = set(pipeline_cfg.get("milestones", ["shot_11", "shot_16"]))

    for shot in shots_cfg["shots"]:
        if shot.get("mode") == "passthrough":
            continue
        sid = shot["id"]
        shot_dir = shots_root / sid
        orig_frames = sorted((shot_dir / "orig_12fps").glob("frame_*.png"))
        batches = compute_shot_batches(len(orig_frames), passthrough_frames=shot.get("passthrough_frames", []))

        state = load_state(state_path)
        s_batches = state.get("shots", {}).get(sid, {}).get("batches", {})
        shot_had_pending = False

        for b_spec in batches:
            b_idx = int(b_spec["batch_idx"])
            b_status = s_batches.get(str(b_idx), {}).get("status")
            if b_status in ("passed", "circuit_breaker_fallback"):
                continue

            if completed_this_run >= max_batches:
                break

            shot_had_pending = True
            prep = prepare_batch_input(sid, b_idx, pipeline_cfg_path, shots_cfg_path)
            base_prompt = prep["prompt"]
            ref_imgs = [
                Path(prep["grid_in_path"]),
                Path(prep["char_6view_path"]),
            ] + [Path(p) for p in prep["local_view_paths"][:2]]

            retry_feedback = ""
            for attempt in range(1, max_retries + 1):
                cand_path = cache_dir / f"{sid}_b{b_idx:02d}_try{attempt}.jpg"
                full_prompt = base_prompt + (f"\n\nCRITICAL RETRY CORRECTION: {retry_feedback}" if retry_feedback else "")
                print(f"\n>>> [{sid} Batch {b_idx}/{len(batches)}] Attempt {attempt}/{max_retries} generating 2K grid...", flush=True)
                try:
                    gen_info = _generate_with_resilience(
                        prompt=full_prompt,
                        image_paths=ref_imgs,
                        out_path=cand_path,
                        primary_model=img_model,
                        base_url=base_url,
                        api_key_env=api_key_env,
                        keychain_service=keychain_service,
                    )
                except RuntimeError as qe:
                    if "LONG_QUOTA_429:" in str(qe):
                        quota_stopped = True
                        quota_error_msg = str(qe)
                        print(f"[QUOTA_STOP] Hit long 429 quota ceiling at {sid} B{b_idx}: {quota_error_msg[:300]}", flush=True)
                        break
                    raise

                print(f"    Generated in {gen_info['elapsed_sec']}s ({gen_info['bytes']//1024} KB). Running Gate 1 & Gate 2...", flush=True)

                # Gate 1 (CPU Anchor SSIM) for batch >= 2
                if b_idx >= 2:
                    g1 = record_attempt_and_decide(
                        shot_id=sid,
                        batch_idx=b_idx,
                        candidate_grid_path=str(cand_path),
                        gate1_only=True,
                        pipeline_cfg_path=pipeline_cfg_path,
                        shots_cfg_path=shots_cfg_path,
                    )
                    if g1["action"] == "RETRY_REQUIRED":
                        print(f"    [GATE 1 RETRY] Anchor SSIM low! Retrying...", flush=True)
                        retry_feedback = (
                            "Previous attempt altered the Top-Left anchor panel. "
                            "Keep the Top-Left panel 100% pixel-identical and untouched!"
                        )
                        continue
                    elif g1["action"] == "CIRCUIT_BREAKER_COMMITTED_BEST":
                        print(f"    [CIRCUIT BREAKER] Committed best fallback for {sid} B{b_idx}.", flush=True)
                        completed_this_run += 1
                        break

                # Gate 2 (Official Gemini VLM Judge)
                verdict = judge_grid_via_gemini_vlm(
                    orig_ref_grid_path=Path(prep["orig_ref_grid_path"]),
                    candidate_grid_path=cand_path,
                    char_6view_path=Path(prep["char_6view_path"]),
                    shot_notes=shot.get("prompt_notes", ""),
                    vlm_model=vlm_model,
                    base_url=base_url,
                    api_key_env=api_key_env,
                    keychain_service=keychain_service,
                )

                g2 = record_attempt_and_decide(
                    shot_id=sid,
                    batch_idx=b_idx,
                    candidate_grid_path=str(cand_path),
                    vlm_verdict=verdict,
                    gate1_only=False,
                    pipeline_cfg_path=pipeline_cfg_path,
                    shots_cfg_path=shots_cfg_path,
                )
                print(
                    f"    [GATE 2] action={g2['action']} ssim={g2.get('anchor_ssim')} "
                    f"scores=(id={verdict.get('identity_score')}, pose={verdict.get('pose_alignment_score')}, light={verdict.get('lighting_integration_score')}) "
                    f"defects={verdict.get('critical_defects')} notes={str(verdict.get('notes', ''))[:110]}",
                    flush=True,
                )
                if g2["action"] in ("PASSED_AND_COMMITTED", "CIRCUIT_BREAKER_COMMITTED_BEST"):
                    completed_this_run += 1
                    break
                else:
                    retry_feedback = (
                        f"Fix defects {verdict.get('critical_defects')}: {verdict.get('notes')}. "
                        "Strictly remove original character remnants, preserve story props and natural facial expression, and keep Top-Left anchor locked."
                    )

            if quota_stopped or completed_this_run >= max_batches:
                break

        if quota_stopped or completed_this_run >= max_batches:
            break

        if shot_had_pending and sid in milestone_shots:
            print(f"\n=== [MILESTONE STAGE 4] Completed {sid} — synthesizing intermediate extended MP4 ===", flush=True)
            m_res = run_stage4_preview(pipeline_cfg_path, shots_cfg_path)
            print(f"=== [MILESTONE DONE] Extended duration={m_res.get('extended_duration_sec')}s ===", flush=True)

    final_state = load_state(state_path)
    all_done = True
    for shot in shots_cfg["shots"]:
        if shot.get("mode") == "passthrough":
            continue
        sid = shot["id"]
        st_s = final_state.get("shots", {}).get(sid, {})
        exp_b = int(st_s.get("expected_batches", 0))
        passed_b = sum(
            1 for v in st_s.get("batches", {}).values() if v.get("status") in ("passed", "circuit_breaker_fallback")
        )
        if passed_b < exp_b:
            all_done = False
            break

    if all_done:
        print("\n=== [ALL BATCHES COMPLETE!] Running Full Stage 4 Master Synthesis ===", flush=True)
        preview_res = run_stage4_preview(pipeline_cfg_path, shots_cfg_path)
        full_res = run_stage4(pipeline_cfg_path, shots_cfg_path)
        return {
            "status": "ALL_COMPLETED",
            "batches_completed_this_run": completed_this_run,
            "full_render": full_res,
            "extended_render": preview_res,
        }
    else:
        print("\n=== [INCREMENTAL STAGE 4] Synthesizing latest contiguous extended MP4 ===", flush=True)
        preview_res = run_stage4_preview(pipeline_cfg_path, shots_cfg_path)
        return {
            "status": "QUOTA_PAUSED" if quota_stopped else "PARTIAL_PAUSED",
            "batches_completed_this_run": completed_this_run,
            "quota_error": quota_error_msg[:400],
            "extended_render": preview_res,
        }
