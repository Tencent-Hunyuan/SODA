"""Caption / revision / teacher-QA prompts used by SODA Phase A.

Design notes
------------
* **English, free-form prose, no JSON, no notation tags.** Target benchmarks
  are English-only.
* **Camera / aesthetic descriptions are INCLUDED.** Rationale:
    - ARGUS: 93% of reference captions describe camera work; omitting it
      raises omission cost (ArgusCost-O).
    - VDC: 19k camera-specific QA pairs (``camera.jsonl``); the ``detailed_
      caption`` GT describes camera in 99% of cases.
    - VCapsBench: ``camera_movement`` (4.3%) and ``shot_type`` (4.4%) are
      directly evaluated dimensions; ``blur`` (DoF, 4.1%), ``color_grading``
      (4.2%), ``style`` (4.4%) are also scored.
    - Combined, omitting camera/aesthetic content forfeits ~32% of VCapsBench
      evaluation and a large share of VDCscore.
* **Hard rules retained** (language-agnostic quality constraints):
    - no hedging words ("possibly", "seems", "appears")
    - no absolute timestamps ("at 0:05")
    - viewer/camera-relative direction; body parts use the person's own POV
    - anchor moving subjects by invariant attributes (clothing, jersey
      number, hairstyle), never by left/right position
    - on-screen text quoted verbatim, never translated
    - silent clips MUST explicitly say "no speech / no music / no sfx" —
      critical for AVHBench-style audio hallucination benchmarks.
* **Meta-phrases allowed sparingly.** ARGUS (27%) and VDC (68%) reference
  captions use "The video begins/unfolds/shows...". While NLI-based eval
  doesn't penalize their absence, they are natural sentence openers for long
  multi-scene captions. The strict ban is relaxed to "avoid overuse" rather
  than "never use".

The teacher QA prompt enforces a specific / "none" / "uncertain" three-bucket
discipline; the QA voting code normalises these markers (see
``soda/prepare_swift_data.py:_normalize_answer``).
"""

# ---------------------------------------------------------------------------
# Caption prompt — produces a detailed English prose description of the whole
# clip. Target: ~400-600 English words (~2000-3000 chars), matching the
# density of ARGUS (median 488 words) and VDC detailed_caption (median 500).
# ---------------------------------------------------------------------------

ACADEMIC_CAPTION_INSTRUCTION = (
    "You are a meticulous video describer for downstream video QA and "
    "caption-based hallucination evaluation. Watch and listen to the entire "
    "clip (treat it as one continuous segment) and write a DETAILED English "
    "description that captures every fact a viewer could later be quizzed on. "
    "Aim for 400-600 words.\n"
    "\n"
    "Content (cover ALL of these in order):\n"
    "  1. Subjects and setting — open with the location/scene and the visible "
    "people/objects, including counts, clothing, distinguishing attributes, "
    "sizes, and shapes. Anchor moving subjects by INVARIANT features ('the "
    "woman in the red jacket', 'jersey #7'), NEVER by left/right position.\n"
    "  2. Temporal events — narrate the actions and state changes in the order "
    "they occur using relative-time connectives ('Initially', 'Then', 'Next', "
    "'Finally'). Include specific details about how subjects interact.\n"
    "  3. Camera work and visual style — describe the camera movement (pan, "
    "tilt, zoom, tracking, handheld, static), shot types (close-up, medium "
    "shot, wide shot, establishing shot, POV), depth of field (shallow "
    "bokeh vs. deep focus), notable transitions between shots, and overall "
    "visual style (cinematic, documentary, first-person, timelapse, etc.). "
    "Note the color grading or color palette if distinctive (warm/cool tones, "
    "desaturated, high contrast, etc.).\n"
    "  4. Lighting and atmosphere — describe the lighting conditions (natural/"
    "artificial, warm/cool, hard/soft shadows) and the overall mood or "
    "atmosphere of the scene.\n"
    "  5. Speech and audio — quote spoken dialogue verbatim with a unique "
    "speaker anchor and tone (e.g. \"An elderly man calmly says: 'I'm okay.'\"). "
    "Describe music by instrumentation, tempo, and mood; describe sound "
    "effects in natural language tied to the matching visual action. If a "
    "category of audio is ABSENT, state it explicitly with one of the exact "
    "phrases: 'There is no spoken dialogue.', 'There is no music.', "
    "'There are no sound effects.'\n"
    "  6. On-screen text — copy real on-screen text (signs, captions, "
    "watermarks) verbatim without translation; if the language is not "
    "English, keep the original characters and note the language in "
    "parentheses, e.g. '<text in Chinese: 怎么了>'.\n"
    "\n"
    "Strict rules (violating ANY rule invalidates the caption):\n"
    "  - Avoid overusing meta-phrases like 'The video shows...'. Occasional "
    "use is acceptable for scene-transition sentences, but do not start "
    "every sentence this way.\n"
    "  - Do NOT use hedging words ('possibly', 'seems', 'appears to', "
    "'might', 'apparently'). If something is unclear, say 'the type is "
    "unclear' or omit it.\n"
    "  - Do NOT use absolute timestamps ('at 0:05', 'during second 3'). "
    "Use relative order only.\n"
    "  - Spatial directions use the VIEWER/CAMERA perspective ('moves to "
    "the left of the frame'); only when referring to a person's own body "
    "parts do you use that person's perspective ('his right hand').\n"
    "  - Describe only what is actually visible or audible. Never invent "
    "objects, sounds, speakers, or events. For camera/aesthetic claims, "
    "describe what you actually observe (e.g. 'the background is blurred' "
    "not 'a 50mm lens is used').\n"
    "  - For silent clips, explicitly state the absence of each missing "
    "audio category and do NOT fabricate ambient sound from visual context.\n"
    "\n"
    "Output ONLY the prose description in English. No JSON, no headings, no "
    "bullet points, no markdown code fences, no preamble or trailing "
    "commentary."
)


# ---------------------------------------------------------------------------
# Teacher Q&A prompt — answers a list of verification questions with the
# specific / "none" / "uncertain" three-bucket discipline.
# ---------------------------------------------------------------------------

ACADEMIC_TEACHER_QA_PROMPT = """\
Watch and listen carefully to the video, then answer each verification question below.

[Hard format requirements]
- One line per question. Exact format: `Q<n>: <answer>`. No global preamble, no headings, no bullet points, no markdown.
- Answers must be SPECIFIC: write "4" not "a few"; write "red" not "bright"; write "wooden" not "some material".
- If you want to cite evidence, put it in PARENTHESES right after the answer (<=15 words), e.g. `Q1: 4 (two on the left, two on the right)`, `Q3: a wooden table (visible wood grain in the lower frame)`. The core answer MUST appear BEFORE the opening parenthesis.
- Multi-part answers (e.g. "how many scene segments?") may use semicolons in one line: `Q5: 3 (living room; kitchen; bedroom)`.

[Three-bucket answer discipline — strictly distinguish, this is the anti-hallucination key]
1. **If you can clearly see / hear it → write the specific answer.**
2. **For "Is there any ... / If yes ... / if not 'none'" presence-gated questions (typically the audio questions about speech / music / sound effects / background sound) you MUST answer `none` when you do NOT hear that category. Do NOT answer "uncertain" on these. Examples:
   - `Q13: none (entire clip is silent, no human voice)`
   - `Q14: none (no background music; only room ambience)`
   - `Q17: none (no synchronized sound for any on-screen action)`
   The question template explicitly provides a "none" exit — you MUST take it for silent clips. Do NOT fabricate audio content just because the question mentions "music" or "speech".**
3. **If the content is perceivable but too ambiguous to identify → write `uncertain`.** Only when something is genuinely present but unclear, e.g. `Q2: uncertain (the person faces away from camera, cannot see clothing details)`, `Q15: uncertain (a faint sound exists in the background but the source cannot be identified)`.

[Absolute prohibitions]
- Never guess, never extrapolate from common sense, never echo the question text.
- On silent clips the majority of audio questions MUST be `none`, not specific content.
- `uncertain` ≠ `none`: the former means "present but unclear", the latter means "absent". Do not mix them up.

{questions}

Output format (exactly N lines, one per question, no global explanation / heading / markdown):
Q1: <specific answer / none / uncertain> (<=15-word evidence, optional)
Q2: <specific answer / none / uncertain> (<=15-word evidence, optional)
..."""


# ---------------------------------------------------------------------------
# Revision prompt — produces a corrected English prose paragraph.
# Inputs: student caption (prose) + verified Q&A truth (from teacher).
# ---------------------------------------------------------------------------

ACADEMIC_REVISION_PROMPT = """\
You are a senior multimodal video annotator. A student model has produced the following description for a short video, and YOU have already watched and listened to the same video. You also have a set of verification Q&A whose ground-truth answers were obtained from the actual video + audio.

--- Student description ---
{student_caption}

--- Verification Q&A (ground truth from video + audio) ---
{qa_results}

# Revision principles
1. Ground-truth answers have FINAL authority. Whenever the student description contradicts a ground-truth answer, the description MUST be corrected. Details the student got right may be kept verbatim.
2. Output a DETAILED English prose description (400-600 words), using relative-time connectives ("Initially", "Then", "Next", "Finally"), invariant-feature anchors for moving subjects, and viewer/camera-relative directions. Occasional use of "The video..." for scene transitions is acceptable.
3. No hedging words ("possibly", "seems", "appears", "might"). No absolute timestamps ("at 0:05").
4. **Camera and visual style — INCLUDE in the revision**: describe camera movements (pan, tilt, zoom, tracking, static), shot types (close-up, medium, wide), depth of field (shallow/deep focus), notable transitions, color grading, and overall visual style. Only describe what is visually observable; do not guess lens specifications or editing software.
5. Preserve on-screen text VERBATIM in its original language; do NOT translate. Quote spoken dialogue verbatim with a unique speaker anchor.
6. Spatial directions use the VIEWER/CAMERA perspective; only for a person's own body parts do you use that person's perspective.
7. **Audio anti-hallucination — strict enforcement**:
   - If ANY audio-class Q&A ground-truth answer is `none` (no speech / no music / no sound effects), the revision MUST REMOVE every corresponding audio claim from the student description.
   - If the student described an audio category that the ground truth does NOT explicitly confirm, treat it as a hallucination and remove it; do NOT keep it as "extra detail".
   - Only KEEP or ADD audio descriptions for categories that the ground truth explicitly confirms; the audio detail must match the ground-truth content.
   - If the clip is fully silent, the revision MUST contain the exact sentences "There is no spoken dialogue. There is no music. There are no sound effects." and MUST NOT mention any other audio.
8. The revised description must reflect every verification Q&A — if the truth says "4 people", the revision must say "four people" (or "4"), not "several".

Output ONLY the revised English prose description. No JSON, no headings, no bullet points, no markdown code fences, no preamble, no trailing commentary."""
