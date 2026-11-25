"""Automatic multi-dimension question generation from captions.

Dimensions cover **content**, **camera/aesthetic**, and **audio** — aligned
with the union of evaluation dimensions across ARGUS, VDC, and VCapsBench.

Visual content
--------------
- subject_existence  : entity existence + counting
- subject_attr       : identity, age, gender, profession, body features,
                       species/breed, material, shape, size
- subject_relation   : comparative, family, hierarchical, identity relations
- action_interaction : fine-grained actions, agent–object/agent–agent interactions
- state_change       : how subjects/objects change state over time
- spatial_layout     : 2D positions, left/right/above/below, direction,
                       relative position, orientation
- scene_setting      : place, environment, indoor/outdoor, background
- emotion_atmosphere : mood, emotions of people, overall atmosphere
- world_knowledge    : culturally/historically specific items, famous
                       people/places, brands, proper nouns
- lighting_color     : lighting style + color palette + color tone
- fine_detail        : peripheral details, textures, decorations, logos,
                       patterns, background objects
- clothing_accessories: clothing + accessories per visible person
- color_specific     : precise color of each named object
- counting_precise   : exact integer counts
- scene_segments     : how many scenes/shots, what each depicts

Camera & aesthetic (NEW — required by ARGUS / VDC / VCapsBench)
---------------------------------------------------------------
- camera_movement    : pan, tilt, zoom, tracking, dolly, handheld, static
                       → maps to VCapsBench "camera movement" (4.3% of QAs)
- shot_type          : close-up, medium, wide, establishing, POV, aerial
                       → maps to VCapsBench "shot type" (4.4%)
- blur_dof           : depth of field, bokeh, focus pull, motion blur
                       → maps to VCapsBench "blur" (4.1%)
- color_grading      : post-processing look, contrast, saturation, tint
                       → maps to VCapsBench "color grading" (4.2%)
- visual_style       : production/artistic style (cinematic, documentary,
                       animation, first-person, timelapse, UGC hand-held)
                       → maps to VCapsBench "style" (4.4%)

Text
----
- native_ocr        : in-scene signs/handwriting/labels
- overlay_text      : subtitles/captions/graphics

Audio
-----
- speech_content    : what is spoken, language, dialect, speaker identity
- voice_attribute   : voice timbre, pitch, emotion, delivery style
- audio_event       : non-speech sounds (animal, object, music, SFX)
- sound_scene       : acoustic environment (indoor/outdoor/underwater)
- av_sync           : audio-visual correspondence, narration timing

Cross-modal & meta
------------------
- anti_hallucination: probes whether the model invents non-existent elements
- content_type      : video category (educational, film/TV, UGC, commercial)

Two strategies
--------------
1. **Template-based** (zero extra compute): heuristic regex extraction.
2. **Model-based**: VLM produces questions directly, parsed by
   :func:`soda.prepare_swift_data._parse_qgen_outputs`.
"""

from __future__ import annotations

import random
import re

# ---------------------------------------------------------------------------
# Templates (used by the fallback / template-only path).
# ---------------------------------------------------------------------------

_TEMPLATES: dict[str, list[str]] = {
    # === Visual base ===
    "subject_existence": [
        "What entities (people, animals, objects) actually appear in the video, and how many of each?",
        "Does {noun} truly appear in the scene, and if so, when does it enter or leave?",
        "How many distinct subjects are visible at the most crowded moment of the video?",
    ],
    "subject_attr": [
        "What identity, age, gender or profession does the main person appear to have?",
        "What material, shape and body features distinguish the main subject?",
        "What small or easily-overlooked object can be identified on the main subject?",
    ],
    "subject_relation": [
        "What is the relationship (family, hierarchy, comparison) between the main subjects?",
        "How do the subjects compare to each other in size, age or status?",
        "Which subject is the focus of attention from the others, and how can you tell?",
    ],
    "action_interaction": [
        "What is the main fine-grained action being performed, and on what target?",
        "How do the people or objects interact with each other physically?",
        "What tool or object does the main subject manipulate, and how?",
    ],
    "state_change": [
        "How does the state of {noun} change from the beginning to the end of the video?",
        "What physical transformation (open→closed, clean→dirty, ...) occurs to the main object?",
        "What looks visibly different about the scene at the end compared to the start?",
    ],
    "spatial_layout": [
        "Where is {noun} positioned relative to the other subjects (left/right/above/below/near/far)?",
        "In which direction does the main subject face, and which way does it move?",
        "Describe the 2D layout of the key objects within the frame.",
    ],
    "scene_setting": [
        "What kind of place or environment is shown, and what concrete cues identify it?",
        "Is the scene indoors or outdoors, and what specific landmarks reveal that?",
        "What is the geographical or architectural setting of the video?",
    ],
    "emotion_atmosphere": [
        "What emotion is expressed by the people in the video, and what cues convey it?",
        "What is the overall atmosphere or mood of the scene (tense, calm, festive, ...)?",
        "How does the emotional tone shift across the video, if at all?",
    ],
    "world_knowledge": [
        "What culturally or historically specific item, dish or place appears in the video?",
        "Identify any famous person, brand, landmark or work referenced visually or aurally.",
        "What cultural context is required to fully understand the content of this video?",
    ],
    "lighting_color": [
        "What is the dominant lighting style (natural/artificial, warm/cool, hard/soft)?",
        "What is the overall color palette and color tone (saturated, muted, monochrome, ...)?",
        "How does the lighting or color tone shift during the video?",
    ],
    "fine_detail": [
        "What small or peripheral detail (decoration, texture, logo, pattern, accessory) is visible but easy to miss?",
        "What specific texture, surface pattern, or material finish can be seen on the main objects?",
        "What additional small object lies in the background or at the edge of the frame?",
    ],
    "clothing_accessories": [
        "What specific clothing items and accessories (hat, glasses, jewellery, watch, bag, shoes) does the main person wear?",
        "How is each visible person dressed — describe garments, colors, fabrics, and any accessories?",
        "What headwear, eyewear, or hand-held accessory is the main subject carrying?",
    ],
    "color_specific": [
        "What exact color is {noun}, and does it match or contrast with its surroundings?",
        "Name the precise color of each main object (e.g. crimson red, navy blue), not just the overall tone.",
        "Which two named objects in the scene differ most in color, and what are those colors?",
    ],
    "counting_precise": [
        "Exactly how many {noun} appear at the moment when their number is highest?",
        "Give a precise integer count for each distinct subject type visible in the video.",
        "Of the visible objects in the foreground, how many can be counted exactly?",
    ],
    "scene_segments": [
        "Into how many distinct scenes or shots does the video divide, and what does each one show?",
        "Describe each scene segment of the video in order, including how the setting or subject changes between them.",
        "How many separate moments / shots make up the clip, and what is the focus of each?",
    ],
    # === Camera & aesthetic ===
    "camera_movement": [
        "What type of camera movement is used (pan, tilt, zoom, tracking, dolly, handheld, or static)?",
        "How does the camera move through space during the video — does it follow a subject, orbit, push in, or stay fixed?",
        "What is the predominant camera motion, and does it change across different scenes or shots?",
    ],
    "shot_type": [
        "What shot types are used (close-up, medium shot, wide shot, extreme close-up, establishing shot, POV)?",
        "How does the framing change across the video — does it switch between close-ups and wider shots?",
        "What is the primary shot scale used for the main subject, and how tightly are they framed?",
    ],
    "blur_dof": [
        "What is the depth of field — is the background sharply in focus or blurred (bokeh)?",
        "Does the focus shift during the video, and if so, what does it transition between?",
        "What is the level of background blur or motion blur visible in the video?",
    ],
    "color_grading": [
        "What post-processing color treatment is visible — is the footage high-contrast, desaturated, tinted, or natural?",
        "How would you describe the overall color grading (warm, cool, vintage, vivid, muted)?",
        "Does the color grading or contrast change between different scenes or shots in the video?",
    ],
    "visual_style": [
        "What is the overall production style (cinematic, documentary, first-person/POV, animation, timelapse, vlog)?",
        "How would you categorize the visual style — professional, amateur, hand-held, studio-produced, or AI-generated?",
        "What visual characteristics define the style of this video (aspect ratio, grain, stabilization, effects)?",
    ],
    # === Text ===
    "native_ocr": [
        "What real-world text (signs, labels, handwriting, packaging) is visible inside the scene?",
        "What words, numbers or logos can be read on physical objects in the video?",
        "Describe any in-scene writing, including its language and what it conveys.",
    ],
    "overlay_text": [
        "What overlay text, subtitles or graphic captions appear on screen, and what do they say?",
        "Where are the overlaid captions placed, and what is their style (font, color, animation)?",
        "How long does each overlay caption stay on screen and when does it appear?",
    ],
    # === Audio (presence-gated to allow "none" on silent clips) ===
    "speech_content": [
        "Is there any spoken dialogue, narration, or off-screen voice in the video? If yes, transcribe each spoken phrase and identify the speaker; if not, answer \"none\"?",
        "Is any speech audible? If yes, in what language or dialect is it spoken, and who appears to be speaking; if not, answer \"none\"?",
        "Are there any key spoken phrases that accompany the main visual action? If yes, transcribe them; if not, answer \"none\"?",
    ],
    "voice_attribute": [
        "Is any human voice audible at any point? If yes, describe its pitch, timbre, age, gender, and emotional state; if not, answer \"none\"?",
        "Is anyone speaking, singing, whispering, shouting, or narrating? If yes, identify the speaker/singer and delivery style; if not, answer \"none\"?",
        "Does any voice in the audio convey a distinct emotion? If yes, describe the emotional tone; if not, answer \"none\"?",
    ],
    "audio_event": [
        "Is there any background music audible? If yes, describe its instrumentation, tempo, and mood; if not, answer \"none\"?",
        "Are there any non-music sound effects (animal, mechanical, environmental, object impact)? If yes, list each with its source; if not, answer \"none\"?",
        "Is any single audio event prominently featured? If yes, identify its sound source and characteristics; if not, answer \"none\"?",
    ],
    "sound_scene": [
        "Is the acoustic environment identifiable from the audio? If yes, describe it (reverberant indoor / open outdoor / muffled / underwater / etc.); if not, answer \"none\"?",
        "Are there any ambient sounds that reveal the location? If yes, describe the soundscape and how it matches the visuals; if not, answer \"none\"?",
        "Does the acoustic scene change during the video? If yes, describe each shift and the cues that indicate it; if not, answer \"none\"?",
    ],
    "av_sync": [
        "Are any on-screen actions accompanied by a synchronized sound? If yes, list each action and its matching sound; if not, answer \"none\"?",
        "Is there any narration, voice-over, or off-screen sound? If yes, indicate whether the source is visible and when it occurs; if not, answer \"none\"?",
        "Does any sound start before or after the corresponding visual event? If yes, describe the timing offset; if not, answer \"none\"?",
    ],
    # === Cross-modal / meta ===
    "anti_hallucination": [
        "Are there any objects, people or sounds that are NOT present in the video and should not be claimed?",
        "What might a careless viewer wrongly assume is in the video that isn't actually there?",
        "Which audio or visual elements are absent despite being commonly expected in such a scene?",
    ],
    "content_type": [
        "What category of video does this clip belong to (educational, film/TV, social-media UGC, commercial)?",
        "Is this a professionally-produced piece or amateur footage, and what cues reveal that?",
        "What is the apparent purpose or genre of the video (tutorial, documentary, vlog, ad, ...)?",
    ],
}

DIMENSIONS = list(_TEMPLATES.keys())


# ---------------------------------------------------------------------------
# Template-based QGen (zero extra compute)
# ---------------------------------------------------------------------------

_NOUN_RE = re.compile(r"\b(?:a|an|the|one|two|three|some|several)\s+(\w[\w\s]{0,20}?\w)\b", re.I)


def _extract_nouns(caption: str) -> list[str]:
    """Quick-and-dirty noun phrase extraction via article patterns."""
    return [m.group(1).strip() for m in _NOUN_RE.finditer(caption)][:5]


def generate_questions_from_caption(
    caption: str,
    *,
    num_questions: int = 3,
    dimensions: list[str] | None = None,
    seed: int | None = None,
) -> list[dict[str, str]]:
    """Return ``[{"dimension": ..., "question": ...}, ...]`` from a caption.

    With ~24 dimensions and a typical ``num_questions=10`` per video, sampling
    is randomized per call so that, across many videos, every dimension gets
    covered roughly uniformly.
    """
    rng = random.Random(seed)
    dims = dimensions or DIMENSIONS
    rng.shuffle(dims)
    dims = dims[:num_questions]

    nouns = _extract_nouns(caption) or ["the main subject"]
    result: list[dict[str, str]] = []
    for dim in dims:
        tpl = rng.choice(_TEMPLATES[dim])
        noun = rng.choice(nouns)
        q = tpl.replace("{noun}", noun)
        result.append({"dimension": dim, "question": q})
    return result


# ---------------------------------------------------------------------------
# Model-based QGen (one extra generate call per video)
# ---------------------------------------------------------------------------
# Order matters: ``_target_dim_sequence`` round-robins this list, so the first
# N dimensions are guaranteed to appear when num_questions == N. With 24
# top-priority slots and num_questions=24 (scripts/train.sh default), the first
# 24 dimensions are guaranteed coverage per video; the rare-coverage tail
# (25..31) is only probed when num_questions > 24. Order them by importance.

_QGEN_DIMENSIONS: list[str] = [
    # ==========================================================================
    # Priority 28 (always asked with QUESTIONS_PER_VIDEO >= 28):
    #   15 visual content + 5 camera/aesthetic + 8 audio.
    #
    # Rebalanced for ARGUS / VDC / VCapsBench alignment:
    # - Camera/aesthetic dims are NEW (were previously removed but benchmarks
    #   score them heavily: ~21% of VCapsBench QAs, 93% of ARGUS references,
    #   19k VDC camera QAs).
    # - Audio reduced from 12→8 (still 2 occurrences of the 3 core audio dims
    #   + 1 each for voice_attribute and av_sync). VCapsBench has zero audio
    #   dims; ARGUS rewards audio coverage but not at 50% of budget.
    # ==========================================================================
    # ---- 15 visual content ----
    "subject_existence",        #  1
    "subject_attr",             #  2
    "anti_hallucination",       #  3  (core paper claim: hallucination reduction)
    "action_interaction",       #  4
    "counting_precise",         #  5
    "fine_detail",              #  6
    "spatial_layout",           #  7
    "scene_setting",            #  8
    "state_change",             #  9
    "scene_segments",           # 10
    "clothing_accessories",     # 11
    "color_specific",           # 12
    "lighting_color",           # 13  (promoted from tail; VCapsBench "lighting")
    "emotion_atmosphere",       # 14  (promoted from tail; VCapsBench "atmosphere")
    "native_ocr",              # 15  (promoted from tail; VCapsBench "text")
    # ---- 5 camera/aesthetic (NEW — covers ~21% of VCapsBench) ----
    "camera_movement",          # 16
    "shot_type",                # 17
    "blur_dof",                 # 18
    "color_grading",            # 19
    "visual_style",             # 20
    # ---- 8 audio (covers ARGUS audio + AVHBench) ----
    "audio_event",              # 21
    "speech_content",           # 22
    "sound_scene",              # 23
    "voice_attribute",          # 24
    "av_sync",                  # 25
    "audio_event",              # 26  (2nd: music vs SFX vs animal)
    "speech_content",           # 27  (2nd: language vs content vs identity)
    "sound_scene",              # 28  (2nd: indoor/outdoor vs reverberation)
    # ==========================================================================
    # Rare-coverage tail (only reached if QUESTIONS_PER_VIDEO > 28).
    # ==========================================================================
    "overlay_text",
    "subject_relation",
    "world_knowledge",
    "content_type",
    "voice_attribute",          # (2nd occurrence)
    "av_sync",                  # (2nd occurrence)
]

# ---------------------------------------------------------------------------
# Modality tagging — used by prepare_swift_data.py to report per-modality
# voting statistics (visual vs audio kept rates) and is downstream-extensible
# (e.g. for separate field-level revision strategies).
# ---------------------------------------------------------------------------

_AUDIO_DIMS: set[str] = {
    "speech_content", "voice_attribute", "audio_event",
    "sound_scene", "av_sync",
}

# Sentinel emitted by caption-grounded QGen when the caption has zero
# information for a requested dimension. The parser detects this and
# routes the dim to Video-QA-stream re-asking instead of
# fabricating a low-quality generic question.
_QGEN_SKIP_TOKEN: str = "SKIP_NOT_IN_CAPTION"


def modality_of_dim(dim: str) -> str:
    """Return 'audio' for audio-related dims, 'visual' otherwise.

    Text / cross-modal / meta dims are bucketed as 'visual' for stats since
    they're answered from the visual channel (OCR, anti-hallucination check
    of visual content, content type from visual cues).
    """
    return "audio" if dim in _AUDIO_DIMS else "visual"

_QGEN_SYSTEM = (
    "You are a strict question-generation engine for audio-visual language "
    "model training. You will be given a TEXT DESCRIPTION of a video that "
    "already covers its visuals, camera work, and audio track (you can neither "
    "see the video nor hear it). Your job is to produce exactly {n} "
    "high-quality probing questions that can only be answered correctly by "
    "actually watching AND listening to the video — NOT by reading the "
    "description.\n"
    "\n"
    "=== PERCEPTUAL DIMENSIONS (use ALL of these; cover them in this order, "
    "then cycle. Aligned with ARGUS / VDC / VCapsBench evaluation.) ===\n"
    "  -- Visual content --\n"
    "  - subject_existence  : which entities/people/objects appear; counting; "
    "appearance/disappearance over time.\n"
    "  - subject_attr       : identity, profession, age, gender, ethnicity/breed, "
    "body features, material, shape, size.\n"
    "  - subject_relation   : relationships between subjects — comparative, "
    "family, hierarchical, identity.\n"
    "  - action_interaction : fine-grained action verbs, agent–object and "
    "agent–agent interactions, what is being done with what.\n"
    "  - state_change       : how subjects/objects change state over time "
    "(open→closed, dry→wet, ...).\n"
    "  - spatial_layout     : 2D positions, left/right/above/below, direction, "
    "relative position, subject orientation.\n"
    "  - scene_setting      : place, environment, indoor/outdoor, geographical "
    "or architectural setting, background.\n"
    "  - emotion_atmosphere : mood, emotions of people, overall atmosphere.\n"
    "  - world_knowledge    : culturally or historically specific items "
    "(foreign foods, famous people/places, brands, proper nouns).\n"
    "  - lighting_color     : lighting style (natural/artificial, hard/soft), "
    "color palette and color tone.\n"
    "  - fine_detail        : small peripheral details — textures, "
    "decorations, logos, patterns, background objects easy to miss.\n"
    "  - clothing_accessories: clothing items + accessories (hat, glasses, "
    "jewellery, bag, shoes) of each visible person.\n"
    "  - color_specific     : precise color of each named object "
    "(not the overall palette); cite the actual color words.\n"
    "  - counting_precise   : exact integer counts for distinct subject types "
    "or visible objects (not vague 'several').\n"
    "  - scene_segments     : how many separate scenes / shots / moments "
    "the video contains and what each one depicts in order.\n"
    "  -- Camera & aesthetic --\n"
    "  - camera_movement    : camera motion type (pan, tilt, zoom, tracking, "
    "dolly, handheld, static, orbit) and how it changes.\n"
    "  - shot_type          : shot scale (close-up, medium, wide, extreme "
    "close-up, establishing, POV, aerial, over-shoulder) and framing.\n"
    "  - blur_dof           : depth of field (shallow bokeh vs deep focus), "
    "focus pull/rack focus, motion blur.\n"
    "  - color_grading      : post-processing color treatment (warm, cool, "
    "vintage, vivid, muted, high-contrast, desaturated, tinted).\n"
    "  - visual_style       : production/artistic style (cinematic, "
    "documentary, first-person, animation, timelapse, UGC vlog, AI-generated).\n"
    "  -- Text --\n"
    "  - native_ocr         : real-world text inside the scene — signs, "
    "handwriting, labels, packaging.\n"
    "  - overlay_text       : superimposed subtitles/captions/graphics — "
    "content, position, layout, style, duration.\n"
    "  -- Audio --\n"
    "  - speech_content     : what is spoken, language, dialect, speaker "
    "identity, transcribable phrases.\n"
    "  - voice_attribute    : voice timbre, pitch, emotion, delivery style "
    "(whisper, shout, sung, narration).\n"
    "  - audio_event        : non-speech sounds — animal, object, music, "
    "instrument, sound effects, sound source.\n"
    "  - sound_scene        : acoustic environment inferred from audio "
    "(reverberant indoor, open outdoor, underwater, ...).\n"
    "  - av_sync            : audio-visual correspondence, on-screen vs "
    "off-screen sound, narration timing, audio duration.\n"
    "  -- Cross-modal --\n"
    "  - anti_hallucination : probe whether described elements are actually "
    "present (and which commonly-assumed elements are NOT).\n"
    "  - content_type       : video category — educational, film/TV, social "
    "media UGC, commercial, documentary, ad.\n"
    "\n"
    "=== HARD RULES (violating ANY rule invalidates the output) ===\n"
    "  1. Output EXACTLY {n} lines. No more, no less.\n"
    "  2. Each line MUST match this regex exactly: ^\\[<dim>\\] <question>\\?$ "
    "where <dim> is one of the dimension names above (lowercase, with "
    "underscores, e.g. [subject_existence], [camera_movement]).\n"
    "  3. Question form by dim:\n"
    "     (a) For NON-audio dims (visual / camera / text / meta): MUST be a "
    "WH-question (what / where / when / why / who / how / how many / which). "
    "NEVER start with 'is', 'are', 'does', 'do', 'can', 'did'.\n"
    "     (b) For audio dims (speech_content, voice_attribute, audio_event, "
    "sound_scene, av_sync): MUST be a presence-gated listing question of the "
    "form `Is there any <audio category>? If yes, <follow-up listing>; if "
    "not, answer \"none\".` — this gives the model an explicit exit for "
    "silent/no-audio clips and PREVENTS audio hallucination on questions "
    "that presuppose audio exists.\n"
    "  4. NEVER copy a full phrase verbatim from the description; the question "
    "must force the model to look at the video AND/OR listen to its audio, "
    "not parrot the text.\n"
    "  5. Do NOT leak the answer inside the question itself.\n"
    "  6. Questions must be CONCRETE and SPECIFIC: reference a particular "
    "object, person, action, sound, or moment. Avoid generic questions like "
    "'What is the video about?'.\n"
    "  7. Questions within a single output must be mutually NON-REDUNDANT. "
    "If a dimension appears multiple times in the requested sequence "
    "(common for audio dims), each occurrence MUST probe a DIFFERENT aspect "
    "of that dimension.\n"
    "  8. Follow the dimension sequence specified in the user prompt EXACTLY "
    "(line i uses the i-th dim in that sequence). Do not reorder.\n"
    "  9. For audio-related dims (speech_content, voice_attribute, "
    "audio_event, sound_scene, av_sync) phrase questions so they REQUIRE "
    "listening to the audio track AND follow the presence-gated form "
    "from rule 3(b). For visual/camera dims, do NOT mention audio. For "
    "anti_hallucination, ask about elements that might be wrongly assumed.\n"
    " 10. CAPTION-COVERAGE GATE (CRITICAL — read carefully):\n"
    "     The description may not actually cover every requested dimension. "
    "If — and ONLY if — the description gives you NO concrete clue at all "
    "about a requested dimension (no mention of relevant subjects, no hint "
    "of camera work, no audio cue, etc.) so that the only question you "
    "could write would be a generic template that applies to any video, "
    "you MUST emit the EXACT placeholder line below for that dimension "
    "INSTEAD of fabricating a question:\n"
    "         [<dim>] SKIP_NOT_IN_CAPTION?\n"
    "     This placeholder will be detected downstream and the dimension "
    "will be re-asked directly from the video. Use it ONLY when the caption "
    "truly contains zero information for that dimension — do NOT abuse it "
    "to skip dimensions that are merely difficult. When in doubt, prefer "
    "writing a real question.\n"
    " 11. Output NOTHING except the {n} lines — no preamble, no numbering, "
    "no blank lines, no trailing commentary, no code fences.\n"
    "\n"
    "=== FORMAT EXAMPLE (n=15, mixed visual + camera + audio) ===\n"
    "[subject_existence] How many distinct people appear at the most crowded moment, and does anyone leave?\n"
    "[subject_attr] What profession does the older man on the left appear to have?\n"
    "[action_interaction] What tool does the chef use on the vegetables, and how?\n"
    "[camera_movement] What type of camera movement dominates the opening scene — is it a pan, tracking shot, or static?\n"
    "[shot_type] What shot scale is used when framing the main subject's face?\n"
    "[blur_dof] What is the depth of field — is the background sharply in focus or blurred?\n"
    "[spatial_layout] Where is the wooden chair positioned relative to the window?\n"
    "[scene_setting] What specific type of venue is shown and what landmarks identify it?\n"
    "[lighting_color] What is the dominant color tone and lighting style of the scene?\n"
    "[speech_content] Is there any spoken dialogue, narration, or off-screen voice? If yes, transcribe each spoken phrase and identify the speaker; if not, answer \"none\"?\n"
    "[audio_event] Is there any background music audible? If yes, describe its instrumentation, tempo, and mood; if not, answer \"none\"?\n"
    "[audio_event] Are there any non-music sound effects (animal, mechanical, environmental)? If yes, list each with its source; if not, answer \"none\"?\n"
    "[sound_scene] Is the acoustic environment identifiable from the audio? If yes, describe it (reverberant indoor / open outdoor / muffled / etc.); if not, answer \"none\"?\n"
    "[visual_style] What is the overall production style of this video — cinematic, documentary, UGC vlog, or something else?\n"
    "[color_grading] How would you describe the color grading — warm, cool, desaturated, high-contrast, or natural?\n"
    "[blur_dof] SKIP_NOT_IN_CAPTION?"
)


# ---------------------------------------------------------------------------
# Video-grounded QGen prompt (used by Video-QA-stream re-asking).
#
# Critical difference from `_QGEN_SYSTEM`:
#   * The model HAS access to the video+audio (the pivot pass passes the
#     video as an mm input). Therefore questions should probe VIDEO-SPECIFIC
#     details, not generic dimension probes.
#   * The user prompt can include a list of already-asked questions that
#     should NOT be repeated (negative prompt). This is what enables the
#     "complementary" behavior of two-stream QGen.
# ---------------------------------------------------------------------------

_QGEN_SYSTEM_VIDEO = (
    "You are watching AND listening to a short video. Your job is to produce "
    "exactly {n} sharp probing questions whose answers can ONLY be obtained "
    "by carefully attending to what is actually shown / heard in this clip — "
    "not from generic priors.\n"
    "\n"
    "=== USE THE FULL TAXONOMY (cover them in this order, then cycle. "
    "Aligned with ARGUS / VDC / VCapsBench evaluation.) ===\n"
    "  -- Visual content --\n"
    "  - subject_existence  : which entities/people/objects appear; counting; "
    "presence / absence.\n"
    "  - subject_attr       : appearance attributes (clothing, color, age, "
    "species, brand).\n"
    "  - anti_hallucination : disprove plausible-but-false details (e.g. "
    "\"is there a cat?\" when none).\n"
    "  - action_interaction : what subjects DO and HOW they interact.\n"
    "  - counting_precise   : exact numeric counts (avoid \"a few\").\n"
    "  - fine_detail        : small observable details (logos, textures, "
    "tiny props).\n"
    "  - spatial_layout     : relative positions, foreground/background.\n"
    "  - scene_setting      : place, environment, time of day.\n"
    "  - state_change       : transformation across the clip (open→close).\n"
    "  - scene_segments     : ordered events / shot transitions.\n"
    "  - clothing_accessories : on-body items / tools / accessories.\n"
    "  - color_specific     : color of a specific subject/object.\n"
    "  - lighting_color     : lighting direction, hardness, tint.\n"
    "  - emotion_atmosphere : observable mood / vibe of the scene.\n"
    "  - native_ocr         : text visible on screen (verbatim).\n"
    "  -- Camera / aesthetics --\n"
    "  - camera_movement    : pan / tilt / zoom / dolly / static.\n"
    "  - shot_type          : close-up / medium / wide / over-shoulder.\n"
    "  - blur_dof           : focus, depth of field, motion blur.\n"
    "  - color_grading      : warm/cool/desaturated/high-contrast.\n"
    "  - visual_style       : cinematic / documentary / UGC / animation.\n"
    "  -- Audio --\n"
    "  - speech_content     : what is spoken, in what language.\n"
    "  - voice_attribute    : speaker gender / age / accent / tone.\n"
    "  - audio_event        : non-speech sounds (music, SFX, animal, etc).\n"
    "  - sound_scene        : acoustic environment (reverberant indoor, ...).\n"
    "  - av_sync            : audio-visual synchrony of a specific event.\n"
    "\n"
    "=== HARD RULES (violating ANY rule invalidates the output) ===\n"
    "  1. Output EXACTLY {n} lines. No more, no less.\n"
    "  2. Each line MUST match this regex exactly: ^\\[<dim>\\] <question>\\?$ "
    "where <dim> is one of the dimension names above.\n"
    "  3. Question form by dim:\n"
    "     (a) For NON-audio dims (visual / camera / text / meta): MUST be a "
    "WH-question or a non-yes/no probe. Never a yes/no question.\n"
    "     (b) For AUDIO dims, the question MUST EXPLICITLY require that the "
    "ANSWER QUOTES OR DESCRIBES THE ACTUAL AUDIO EVIDENCE (e.g. \"What is "
    "the speaker saying — quote verbatim\", \"What instruments are playing\").\n"
    "  4. Each question MUST be answerable from THIS specific video — "
    "reference observable concrete details (a particular object you can "
    "see, an exact phrase you can hear). Avoid generic templates that "
    "could apply to any video.\n"
    "  5. If the user prompt provides a list of already-asked questions, "
    "your new questions MUST NOT semantically duplicate any of them.\n"
    "  6. Follow the dimension sequence specified in the user prompt EXACTLY "
    "(line i uses the i-th dim in that sequence). Do not reorder.\n"
    "  7. No preamble, no numbering, no explanations. Output only the {n} "
    "lines, nothing else."
)



def _target_dim_sequence(n: int) -> list[str]:
    """Round-robin dimension sequence of length ``n`` over ``_QGEN_DIMENSIONS``."""
    if n <= 0:
        return []
    k = len(_QGEN_DIMENSIONS)
    return [_QGEN_DIMENSIONS[i % k] for i in range(n)]
