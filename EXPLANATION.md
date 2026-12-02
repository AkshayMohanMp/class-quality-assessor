# Approach & Findings (Brief Explanation)

**Approach & Why:**
We built a hybrid **"Python measures, AI judges, Python decides"** pipeline to evaluate online classes reliably without hallucinating observations or leaking student PII. First, deterministic Python modules extract transcript signals (tutor talk share, student turns, name addressing, opening greetings/introductions, closing recap/homework, praise, and technical complaints), chunked NumPy audio metrics (loudness variation, silence ratio, clipping), and OpenCV/FFmpeg video metrics (face detection ratio, brightness, blur, frozen/black frames). Speaker labels and name parts in `.vtt` transcripts are pseudonymized to `TUTOR`, `S1`, `S2` before any AI call, and optional frames are face-blurred. Next, an LLM judge scores seven rubric criteria (`0–4`) with mandatory `cue_ids`/`frame_ids` citations across parallel runs (`JUDGE_RUNS=3`, median aggregation). Finally, Python verifies every cited ID against the original transcript/frames, computes the weighted score, and assigns confidence (`Low`/`Medium`/`High`).

**What Worked & What Failed:**
Separating deterministic measurement from rubric judgement prevented talk-volume bias (longer or chattier classes do not automatically score higher than concise, warm classes). Content-addressed disk caching and parallel FFmpeg frame seeking kept `.vtt`-assisted runs fast and reproducible, while the `faster-whisper` (`small`, `int8`) fallback handled recordings without transcripts. Purely rule-based local fallback (`ALLOW_EXTERNAL_AI=false`) reliably caught missing openings/closings and technical issues, but struggled to distinguish polite-but-flat classes from genuinely warm, encouraging ones.

**Main Limitations:**
1. The calibration set is small (10 labeled + 2 demo recordings), so thresholds are indicative rather than statistically proven.
2. Text-only AI judging cannot hear acoustic prosody or emotion directly; it relies on wording and loudness-variation hints.
3. Without speaker-labeled `.vtt` files, `faster-whisper` cannot separate `TUTOR` vs. student turns, reducing confidence.
4. Face detection ratios depend on screen-share layouts and cannot prove a camera was off.
