"""Deterministic transcript signal extraction."""

from __future__ import annotations

import re
from typing import Any

from classscore.transcript import TranscriptResult

_GREETING_RE = re.compile(
    r"\b(hello|hi|good\s+(morning|afternoon|evening)|welcome|how\s+are\s+you|nice\s+to\s+meet)\b",
    re.IGNORECASE,
)
_INTRO_RE = re.compile(
    r"\b(introduce|your\s+name|my\s+name|new\s+joiner|first\s+class|where\s+are\s+you\s+from|tell\s+us\s+about)\b",
    re.IGNORECASE,
)
_RECAP_RE = re.compile(
    r"\b(recap|summary|summarize|what\s+did\s+we\s+learn|today\s+we\s+learned|revision|revise)\b",
    re.IGNORECASE,
)
_HOMEWORK_RE = re.compile(
    r"\b(homework|hw|assignment|practice\s+at\s+home|next\s+class|worksheet)\b",
    re.IGNORECASE,
)
_GOODBYE_RE = re.compile(
    r"\b(bye|goodbye|see\s+you|take\s+care|have\s+a\s+(great|good|nice)\s+day)\b",
    re.IGNORECASE,
)
_PRAISE_RE = re.compile(
    r"\b(good\s+job|well\s+done|great|awesome|excellent|fantastic|nice\s+try|super|brilliant|wonderful|correct)\b",
    re.IGNORECASE,
)
_COMPLAINT_RE = re.compile(
    r"\b(can'?t\s+hear|not\s+audible|voice\s+(is\s+)?breaking|echo|lagging|frozen|stuck|network\s+issue|camera\s+off|not\s+visible|blurry)\b",
    re.IGNORECASE,
)
_QUESTION_START_RE = re.compile(
    r"^(what|why|how|who|where|when|which|can\s+you|do\s+you|did\s+you|is\s+it|are\s+you|have\s+you)\b",
    re.IGNORECASE,
)
_STUDENT_PSEUDO_RE = re.compile(r"\bS\d+\b")


def extract_text_signals(transcript: TranscriptResult, video_duration_sec: float | None = None) -> dict[str, Any]:
    """Compute deterministic text & interaction signals from a pseudonymized transcript."""
    cues = transcript.cues
    if not cues:
        return {
            "available": False,
            "source": transcript.source,
            "has_speaker_labels": transcript.has_speaker_labels,
            "cue_count": 0,
            "total_words": 0,
            "detected_language": transcript.detected_language,
        }

    total_duration_sec = video_duration_sec if (video_duration_sec and video_duration_sec > 0) else max(c.end_sec for c in cues)
    duration_min = max(total_duration_sec / 60.0, 0.1)

    total_words = sum(len(c.text.split()) for c in cues)
    first_cue_sec = cues[0].start_sec
    last_cue_sec = cues[-1].end_sec
    coverage_ratio = min(1.0, max(0.0, (last_cue_sec - first_cue_sec) / max(total_duration_sec, 1.0)))

    opening_cutoff = 480.0  # first 8 minutes
    closing_cutoff = max(0.0, total_duration_sec - 480.0)  # last 8 minutes

    opening_greetings = 0
    opening_intros = 0
    closing_recaps = 0
    closing_homeworks = 0
    closing_goodbyes = 0
    praise_count = 0
    complaint_count = 0

    tutor_words = 0
    tutor_cues = 0
    tutor_questions = 0
    student_turns = 0
    students_speaking: set[str] = set()
    students_addressed: set[str] = set()
    all_students: set[str] = set()

    for cue in cues:
        words = len(cue.text.split())
        is_tutor = cue.speaker == "TUTOR"
        is_student = cue.speaker.startswith("S") and cue.speaker[1:].isdigit()

        if is_student:
            all_students.add(cue.speaker)
            students_speaking.add(cue.speaker)
            student_turns += 1
        elif is_tutor:
            tutor_cues += 1
            tutor_words += words
            if "?" in cue.text or _QUESTION_START_RE.search(cue.text.strip()):
                tutor_questions += 1
            for match in _STUDENT_PSEUDO_RE.findall(cue.text):
                students_addressed.add(match)
                all_students.add(match)

        if cue.start_sec <= opening_cutoff:
            if _GREETING_RE.search(cue.text):
                opening_greetings += 1
            if _INTRO_RE.search(cue.text):
                opening_intros += 1

        if cue.start_sec >= closing_cutoff:
            if _RECAP_RE.search(cue.text):
                closing_recaps += 1
            if _HOMEWORK_RE.search(cue.text):
                closing_homeworks += 1
            if _GOODBYE_RE.search(cue.text):
                closing_goodbyes += 1

        if (is_tutor or not transcript.has_speaker_labels) and _PRAISE_RE.search(cue.text):
            praise_count += 1
        if _COMPLAINT_RE.search(cue.text):
            complaint_count += 1

    if transcript.has_speaker_labels:
        tutor_talk_share = round(tutor_words / max(total_words, 1), 3)
        addressed_share = round(len(students_addressed) / max(len(all_students), 1), 3) if all_students else 0.0
    else:
        tutor_talk_share = None
        addressed_share = None

    return {
        "available": True,
        "source": transcript.source,
        "has_speaker_labels": transcript.has_speaker_labels,
        "detected_language": transcript.detected_language,
        "duration_min": round(duration_min, 2),
        "cue_count": len(cues),
        "total_words": total_words,
        "first_cue_sec": round(first_cue_sec, 1),
        "last_cue_sec": round(last_cue_sec, 1),
        "transcript_coverage_ratio": round(coverage_ratio, 3),
        "tutor_talk_share": tutor_talk_share,
        "tutor_cues": tutor_cues if transcript.has_speaker_labels else None,
        "student_turns": student_turns if transcript.has_speaker_labels else None,
        "unique_students_speaking": len(students_speaking) if transcript.has_speaker_labels else None,
        "students_addressed_by_name_share": addressed_share,
        "tutor_questions_per_10min": round((tutor_questions if transcript.has_speaker_labels else 0) / (duration_min / 10.0), 2)
        if transcript.has_speaker_labels
        else None,
        "opening_greetings_count": opening_greetings,
        "opening_intro_count": opening_intros,
        "closing_recap_count": closing_recaps,
        "closing_homework_count": closing_homeworks,
        "closing_goodbye_count": closing_goodbyes,
        "praise_count": praise_count,
        "praise_per_10min": round(praise_count / (duration_min / 10.0), 2),
        "technical_complaint_count": complaint_count,
        "note": (
            "Speaker labels unavailable (Whisper fallback); speaker-specific signals are None."
            if not transcript.has_speaker_labels
            else "Keyword counts are hints only, not scores."
        ),
    }
