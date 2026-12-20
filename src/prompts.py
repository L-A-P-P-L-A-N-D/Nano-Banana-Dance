"""Prompt template library for Stage 1 VLM layout, Stage 2 2x2 grid character replacement, and Stage 3 VLM QC."""

from typing import Any, Dict, List, Optional

DEFAULT_CHARACTER_PROFILE = {
    "replace_target": "the original witch character and her wooden broomstick",
    "short_label": "the fox-eared twin-tail anime girl and her black-and-red mechanical staff",
    "description": (
        "2010s cel-shaded anime style of the 6-view turnaround sheet: upright furry fox ears, "
        "wavy warm-brown twin ponytails, red-and-white horizontal striped headband, black choker, "
        "oversized white-grey hooded long coat with black double stripes, black shorts, black fingerless gloves, "
        "striped dark calf socks, dark boots with red soles, uniform warm-brown fluffy fox tail, "
        "and the long black-and-red mechanical staff."
    ),
    "forbidden_remnants": (
        "NO witch hat, NO purple/black cloak, NO wooden broom. Let her billowing white-grey long coat "
        "and twin ponytails naturally occupy the dynamic silhouette space of the original character's cloak."
    ),
}

STAGE1_VLM_SYSTEM_PROMPT = """You are a 2D anime layout director preparing frame constraints for frame-by-frame character replacement.
Analyze the provided sequential anime frames and return ONLY a valid JSON array (one object per frame):
[
  {
    "frame_idx": 0,
    "camera_angle": "top_down | bottom_up | rear_3/4_left | side_left | side_right | distant_aerial",
    "character_scale": "closeup | medium | small | tiny_silhouette",
    "pose_and_prop": "Exact body orientation, leg bend, coat billow direction, and exact hand contact/distance to the staff",
    "fog_and_lighting": "Exact ambient light color, rim light direction, and cloud/mist occlusion level (0.0 to 1.0)",
    "has_overlay_text": true
  }
]
Be strictly literal about scale and cloud/mist occlusion. Do not invent facial expressions if the character is facing away or tiny."""


STAGE2_GRID_PROMPT_TEMPLATE = """A seamless 2x2 grid of 4 sequential 16:9 2D Japanese anime screenshots. Strictly preserve the exact 2x2 grid layout with ZERO borders, ZERO dividing lines, ZERO margins, and ZERO text.

TASK:
In the target panels of the input 2x2 grid, replace ONLY {replace_target} with {short_label} from the provided 2D anime 6-view turnaround sheet.

STRICT RULES:
1. ANCHOR LOCK (CRITICAL FOR BATCH >= 2):
   {anchor_instruction}
2. CHARACTER & PROP LOCK:
   Match the exact {char_description}
   {forbidden_remnants}
3. BACKGROUND, STORY PROPS & TEXT REMOVAL:
   Keep the exact sky, stars, glowing clouds, lens flares, ground blur, camera angle, framing, and any non-character story props (such as dangling/tumbling items or foreground charms) 100% intact at their exact coordinates. Completely remove ONLY the corner white Japanese/English staff credit text and bottom subtitles, seamlessly filling those text spots with matching background sky/clouds.
4. EXPRESSION, GAZE & NATURAL EMOTIONAL TRANSITION (CRITICAL):
   NEVER paste a static neutral turnaround-sheet face. Strictly inherit each original panel's exact facial micro-expression, eyebrow curve, eyelid/mouth openness, cheek blush, and exact eye-gaze direction, ensuring smooth frame-to-frame in-between continuity from Top-Left -> Top-Right -> Bottom-Left -> Bottom-Right.
5. SEAMLESS ENVIRONMENT INTEGRATION & POSE LOCK:
   Integrate the character organically into the original anime photography lighting — let the shadow planes of her outfit, hair, and skin naturally absorb the scene's ambient tint, under-glow, rim highlights, and cloud-mist occlusion (ZERO bright flat-white sticker/cutout look!). Keep cel lineart crisp and match each panel:
   - Top-Left: {p1_meta}
   - Top-Right: {p2_meta}
   - Bottom-Left: {p3_meta}
   - Bottom-Right: {p4_meta}
{extra_shot_guidance}"""


STAGE3_QC_PROMPT_TEMPLATE = """Evaluate the newly generated panels in this 2x2 anime grid against (A) the original 2x2 source grid and (B) the character 6-view sheet. Return ONLY valid JSON:
{
  "pass": true,
  "identity_score": 1-10,
  "pose_alignment_score": 1-10,
  "lighting_integration_score": 1-10,
  "critical_defects": [],
  "notes": "brief reason"
}
RULES:
- Set pass=false ONLY if identity_score < 7, pose_alignment_score < 7, lighting_integration_score < 7, or critical_defects contains any of: ["witch_hat_bleed", "wooden_broom_bleed", "severe_anatomy_error", "character_missing", "wrong_grid_alignment", "missing_story_prop", "stiff_mismatched_expression", "wrong_staff_orientation"].
- CRITICAL 3D STAFF & BODY ORIENTATION CHECK: Compare the 3D vector/foreshortening of the staff/prop and character body against Image 1 (original source). If Image 1 shows a vertical/foreshortened nose-down dive into the ocean or pure Z-axis dorsal ascent (no horizontal stick sticking out sideways), flag "wrong_staff_orientation" and set pass=false if Image 2 mistakenly draws the character sitting upright sideways on a long horizontal/diagonal pole!
- Verify that facial micro-expressions, eye gaze direction, and ambient lighting color-integration faithfully inherit the original frames with smooth panel-to-panel transition.
- EXPLICIT TOLERANCE: Do NOT fail or penalize for minor background blurring, melting, or slight softening where original subtitles or staff credits were erased. For heavy-mist or tiny-distant frames, prioritize silhouette, color accuracy, and fog blending over fine facial details."""


def format_panel_meta(meta: Dict[str, Any], is_anchor: bool = False) -> str:
    expr_part = f", expression/gaze={meta['expression_and_gaze']}" if meta.get("expression_and_gaze") else ""
    if is_anchor:
        return (
            "LOCKED ANCHOR FRAME (already replaced target character) — keep 100% pixel-identical and unchanged. "
            f"Reference context: angle={meta.get('camera_angle')}, scale={meta.get('character_scale')}, "
            f"pose={meta.get('pose_and_prop')}{expr_part}, lighting={meta.get('fog_and_lighting')}."
        )
    expr_target = (
        f"; expression/gaze={meta['expression_and_gaze']}"
        if meta.get("expression_and_gaze")
        else "; expression/gaze=inherit exact original facial expression and gaze direction smoothly"
    )
    return (
        f"angle={meta.get('camera_angle', 'match_input')}; "
        f"scale={meta.get('character_scale', 'match_input')}; "
        f"pose={meta.get('pose_and_prop', 'match original character pose and staff orientation')}"
        f"{expr_target}; "
        f"lighting/fog={meta.get('fog_and_lighting', 'match original ambient lighting and mist')}; "
        f"remove_text={bool(meta.get('has_overlay_text', meta.get('text_regions', False)))}"
    )


def render_stage2_prompt(
    batch_idx: int,
    panel_metas: List[Dict[str, Any]],
    shot_notes: str = "",
    character_cfg: Optional[Dict[str, Any]] = None,
) -> str:
    char_prof = dict(DEFAULT_CHARACTER_PROFILE)
    if character_cfg:
        char_prof.update({k: v for k, v in character_cfg.items() if v})

    if batch_idx == 1:
        anchor_instruction = "Replace the character consistently across all 4 panels."
    else:
        anchor_instruction = (
            "The Top-Left panel is ALREADY a finalized target-character anchor frame. "
            "Keep the Top-Left panel 100% pixel-faithful and unchanged, and strictly match its exact "
            "lineart thickness, color palette, hair volume, coat shading, and face proportions across "
            "the Top-Right, Bottom-Left, and Bottom-Right panels."
        )

    p_strings = []
    for idx in range(4):
        m = panel_metas[idx] if idx < len(panel_metas) else {}
        is_anchor = (batch_idx >= 2 and idx == 0)
        p_strings.append(format_panel_meta(m, is_anchor=is_anchor))

    extra = f"\nSHOT-SPECIFIC DIRECTIVE: {shot_notes.strip()}" if shot_notes.strip() else ""
    return STAGE2_GRID_PROMPT_TEMPLATE.format(
        replace_target=char_prof["replace_target"],
        short_label=char_prof["short_label"],
        char_description=char_prof["description"],
        forbidden_remnants=char_prof["forbidden_remnants"],
        anchor_instruction=anchor_instruction,
        p1_meta=p_strings[0],
        p2_meta=p_strings[1],
        p3_meta=p_strings[2],
        p4_meta=p_strings[3],
        extra_shot_guidance=extra,
    )
