#!/usr/bin/env python3
"""Nano Banana Dance — command-line interface for frame-by-frame anime character replacement."""

import argparse
import json
from pathlib import Path

from src.api_clients import run_continuous_api_batches
from src.stage0_prep import run_stage0
from src.stage1_meta import run_stage1_api, save_shot_meta
from src.stage2_grid import prepare_batch_input
from src.stage3_qc import record_attempt_and_decide
from src.stage4_post import run_stage4, run_stage4_preview
from src.utils import load_state, load_yaml, resolve_path


def cmd_status(args: argparse.Namespace) -> None:
    p_cfg = load_yaml(args.pipeline_cfg)
    s_cfg = load_yaml(args.shots_cfg)
    state = load_state(resolve_path(p_cfg["paths"]["state_file"]))
    out = {
        "stage0_completed": state.get("stage0_completed", False),
        "stage4_completed": state.get("stage4_completed", False),
        "metrics": state.get("metrics", {}),
        "shots": {},
    }
    for shot in s_cfg["shots"]:
        sid = shot["id"]
        st = state.get("shots", {}).get(sid, {})
        out["shots"][sid] = {
            "count_12fps": st.get("count_12fps"),
            "expected_batches": st.get("expected_batches"),
            "meta_completed": st.get("meta_completed", False),
            "completed_batches": sorted(
                int(k)
                for k, v in st.get("batches", {}).items()
                if v.get("status") in ("passed", "circuit_breaker_fallback")
            ),
            "post_completed": st.get("post_completed", False),
        }
    print(json.dumps(out, ensure_ascii=False, indent=2))


def cmd_stage0(args: argparse.Namespace) -> None:
    res = run_stage0(args.pipeline_cfg, args.shots_cfg)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_stage1(args: argparse.Namespace) -> None:
    target = None if args.all else args.shot
    if not args.all and not args.shot:
        raise SystemExit("Pass `--all` or `--shot <shot_id>` to run Stage 1 metadata extraction.")
    res = run_stage1_api(
        pipeline_cfg_path=args.pipeline_cfg,
        shots_cfg_path=args.shots_cfg,
        target_shot=target,
        force=args.force,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_save_meta(args: argparse.Namespace) -> None:
    meta_list = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
    out_p = save_shot_meta(
        shot_id=args.shot,
        meta_list=meta_list,
        pipeline_cfg_path=args.pipeline_cfg,
        increment_vlm_calls=args.vlm_calls,
    )
    print(json.dumps({"saved": str(out_p), "shot_id": args.shot}, ensure_ascii=False))


def cmd_prepare_batch(args: argparse.Namespace) -> None:
    spec = prepare_batch_input(
        shot_id=args.shot,
        batch_idx=args.batch,
        pipeline_cfg_path=args.pipeline_cfg,
        shots_cfg_path=args.shots_cfg,
    )
    print(json.dumps({k: v for k, v in spec.items() if k != "prompt"}, ensure_ascii=False, indent=2))


def cmd_gate1(args: argparse.Namespace) -> None:
    res = record_attempt_and_decide(
        shot_id=args.shot,
        batch_idx=args.batch,
        candidate_grid_path=args.grid_out,
        vlm_verdict=None,
        gate1_only=True,
        pipeline_cfg_path=args.pipeline_cfg,
        shots_cfg_path=args.shots_cfg,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_gate2(args: argparse.Namespace) -> None:
    verdict = json.loads(args.verdict_json)
    res = record_attempt_and_decide(
        shot_id=args.shot,
        batch_idx=args.batch,
        candidate_grid_path=args.grid_out,
        vlm_verdict=verdict,
        gate1_only=False,
        pipeline_cfg_path=args.pipeline_cfg,
        shots_cfg_path=args.shots_cfg,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_stage4(args: argparse.Namespace) -> None:
    if getattr(args, "preview", False):
        res = run_stage4_preview(args.pipeline_cfg, args.shots_cfg)
    else:
        native24 = None if args.no_native24_passthrough else "ALL"
        res = run_stage4(args.pipeline_cfg, args.shots_cfg, native24_passthrough_shots=native24)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_run_api(args: argparse.Namespace) -> None:
    res = run_continuous_api_batches(
        pipeline_cfg_path=args.pipeline_cfg,
        shots_cfg_path=args.shots_cfg,
        out_cache_dir=args.cache_dir,
        max_batches=args.max_batches,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Nano Banana Dance — frame-by-frame anime character replacement")
    parser.add_argument("--pipeline-cfg", default="config/pipeline.yaml")
    parser.add_argument("--shots-cfg", default="config/shots.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Show pipeline checkpoint status from work/state.json")
    sub.add_parser("stage0", help="Run Stage 0: 6-view slicing, source cleaning, audio & frame extraction")

    p_s1 = sub.add_parser("stage1", help="Run Stage 1 VLM layout metadata extraction via Gemini API")
    p_s1.add_argument("--all", action="store_true", help="Extract meta.json for all non-passthrough shots")
    p_s1.add_argument("--shot", help="Extract meta.json for a specific shot ID")
    p_s1.add_argument("--force", action="store_true", help="Overwrite existing meta.json")

    p_meta = sub.add_parser("save-meta", help="Save externally generated Stage 1 VLM meta.json for a shot")
    p_meta.add_argument("--shot", required=True)
    p_meta.add_argument("--json-file", required=True)
    p_meta.add_argument("--vlm-calls", type=int, default=1)

    p_prep = sub.add_parser("prepare-batch", help="Assemble seamless 2x2 grid_in and prompt for (shot, batch)")
    p_prep.add_argument("--shot", required=True)
    p_prep.add_argument("--batch", type=int, required=True)

    p_g1 = sub.add_parser("gate1", help="Run Stage 3 Gate 1 (CPU top-left anchor SSIM check)")
    p_g1.add_argument("--shot", required=True)
    p_g1.add_argument("--batch", type=int, required=True)
    p_g1.add_argument("--grid-out", required=True)

    p_g2 = sub.add_parser("gate2", help="Run Stage 3 Gate 2 (VLM verdict + slice frames + 3-retry circuit breaker)")
    p_g2.add_argument("--shot", required=True)
    p_g2.add_argument("--batch", type=int, required=True)
    p_g2.add_argument("--grid-out", required=True)
    p_g2.add_argument("--verdict-json", required=True)

    p_s4 = sub.add_parser("stage4", help="Run Stage 4 CPU post-processing, 24fps pipe muxing, compare video & run_report.md")
    p_s4.add_argument("--preview", action="store_true", help="Render preview MP4s from currently completed prefix")
    p_s4.add_argument("--no-native24-passthrough", action="store_true", help="Use 12fps 1-on-2 instead of native 24fps on character-free frames")

    p_api = sub.add_parser("run-api", help="Run continuous Stage 2+3+4 execution via Official Gemini API")
    p_api.add_argument("--max-batches", type=int, default=999)
    p_api.add_argument("--cache-dir", default=None, help="Optional override directory for raw candidate grid JPEGs")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    dispatch = {
        "status": cmd_status,
        "stage0": cmd_stage0,
        "stage1": cmd_stage1,
        "save-meta": cmd_save_meta,
        "prepare-batch": cmd_prepare_batch,
        "gate1": cmd_gate1,
        "gate2": cmd_gate2,
        "stage4": cmd_stage4,
        "run-api": cmd_run_api,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
