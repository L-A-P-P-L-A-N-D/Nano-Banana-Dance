# Nano Banana Dance

**English** · [简体中文](README.zh-CN.md) &nbsp; | &nbsp; [MIT](LICENSE) · [Python 3.10+](requirements.txt) · v0.1.0 pre-release

Replace a character in fast-moving 2D anime, one shot at a time. Nano Banana Dance uses an image model to redraw several frames together. Each new batch carries one finished frame forward to help keep the character recognizable through camera rolls, dives and changes in perspective.

No video generation model or local GPU is required. **Generation and visual review use external APIs** that may incur charges. Frame preparation, optical flow, similarity checks and compositing run locally on the CPU.

## Demo video

<!-- DEMO_VIDEO: Replace the following block with a public, authorized side-by-side video URL. -->
> **Original and replacement, side by side** · Video pending<br>
> 28 seconds · 21 shots · 1920 × 1080 · 24 fps<br>
> Watch for the camera roll during ascent, the hand reaching for a falling object and the head-first dive toward the sea.

The source clip and character sheet are excluded from this release. The [shot list](config/shots.example.yaml) describes the timing and reference views used in the experiment.

## How the shared frame works

| Position | First batch | Next batch |
| --- | --- | --- |
| Top left | Source frame 0 | **Finished frame 3** |
| Top right | Source frame 1 | Source frame 4 |
| Bottom left | Source frame 2 | Source frame 5 |
| Bottom right | Source frame 3 | Source frame 6 |

The [grid builder](src/stage2_grid.py) packs four 16:9 panels into one 2560 × 1440 image. The top-left panel of each subsequent grid acts as a visual reference. Only the three new panels advance the sequence. Frames marked for passthrough skip generation.

1. **Prepare.** [Stage 0](src/stage0_prep.py) splits a six-view character sheet, extracts audio and builds a 24 fps timeline with a 12 fps working sequence.
2. **Describe.** [Stage 1](src/stage1_meta.py) asks a vision-language model (VLM) to describe camera angle, scale, pose, props and lighting. Each shot can use different reference views.
3. **Generate and check.** [Stage 3](src/stage3_qc.py) compares the shared frame against its input using structural similarity (SSIM). A score below 0.78 skips the VLM check. The VLM assesses identity, pose, lighting and critical defects. After three unsuccessful attempts, the pipeline selects the best available candidate and saves alternatives for manual review.
4. **Finish.** [Stage 4](src/stage4_post.py) matches ambient light, adds directional motion blur, reduces flicker and pipes frames to FFmpeg. Optional generative in-betweening creates new drawings for selected shots at 24 fps.

## Quick start

### 1. Install and check locally

Run the following from a macOS or Linux shell. The status check reads the example settings without making a model request.

```bash
git clone https://github.com/L-A-P-P-L-A-N-D/Nano-Banana-Dance.git
cd Nano-Banana-Dance
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p input
cp config/pipeline.example.yaml config/pipeline.yaml
cp config/shots.example.yaml config/shots.yaml
python pipeline.py status
```

### 2. Supply your own inputs

| Default path | What to provide |
| --- | --- |
| `input/source_full_28s.mp4` | A source video with audio. Match the shot list to its duration. |
| `input/char_6view_cel.png` | White background, three columns. Top row = front, left, top. Bottom row = back, right, bottom. |

Edit the local copies of the [pipeline settings](config/pipeline.example.yaml) and [shot list](config/shots.example.yaml). Adjust the character description, unwanted features, timing, reference views and shot prompts. Check the image and VLM model IDs against the models available to your account. The example IDs are configurable.

```bash
python pipeline.py stage0
python tools/build_prerotated_views.py --views-dir assets/views
```

The second command prepares extra dive and roll references used by the example shots. Inspect the cropped views in `assets/views/` before spending API credits.

### 3. Run generation and review

Set `GEMINI_API_KEY` through your environment or use the optional [macOS Keychain helper](tools/secure_keychain_setup.py) with `python tools/secure_keychain_setup.py`. Keep secrets out of source files, YAML and issue reports.

**The following steps send frames and references to the configured provider and may incur charges.** Use only material you have permission to process and share with that provider.

```bash
python pipeline.py stage1 --all
python pipeline.py run-api
```

For a small trial, use `stage1 --shot shot_01` and `run-api --max-batches 1` in place of the full commands. A batch may make several API calls. Run `python pipeline.py status` to inspect the checkpoint in `work/state.json`. Resume with the same settings and inputs. Use a fresh workspace for a different sequence.

The default outputs are `output/full_28s_final.mp4`, `output/full_28s_compare.mp4` and `output/run_report.md`. To render the completed portion locally, run `python pipeline.py stage4 --preview`.

### 4. Optional 24 fps in-betweening

The [in-betweening tool](tools/interpolate_24fps_sakuga.py) places two finished keyframes in the left column and two optical-flow midpoint guides in the right. A third keyframe supplies the next reference. The image model redraws the guides, which **uses additional API calls**.

```bash
python tools/interpolate_24fps_sakuga.py --shots shot_10 shot_11 --mode wind_dive --remux-master
```

For local touch-ups and targeted redraws, see [frame repair](tools/surgical_frame_fix.py). The [engineering guide in Chinese](AGENT.md) covers the architecture and constraints.

## Experiment and limitations

The author recorded approximately 205 generated grids for the 28-second sequence. These figures describe one production run. Independent end-to-end reproduction is pending.

| Task | Grids | Observation |
| --- | ---: | --- |
| Base replacement at 12 fps | 141 | 96 active batches, about 78% passed on the first attempt |
| Selected 24 fps in-betweens | 53 | 48 dual-anchor grids passed on the first attempt |
| Targeted repairs | 11 | Included pose and continuity adjustments |

Identity can drift and hands, props or silhouettes can change shape. Inspect the split-screen render around cuts and fast rotations. Shot-specific prompts, reference views and quality thresholds may need adjustment.

Feedback and reproductions are welcome. Include the shot ID, model IDs, settings and observed result. Remove private paths, credentials and any media you cannot share.

## License

The code is available under the [MIT License](LICENSE). Supply your own authorized input material.
