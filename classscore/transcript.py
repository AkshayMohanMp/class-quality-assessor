"""WebVTT parsing, speaker pseudonymization, and Whisper fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_TIMESTAMP_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class Cue:
    """Single transcript cue with timing, speaker, and text."""

    cue_id: int
    start_sec: float
    end_sec: float
    speaker: str
    text: str


@dataclass
class TranscriptResult:
    """Parsed or transcribed cues with pseudonymization metadata."""

    cues: list[Cue]
    has_speaker_labels: bool
    source: str  # "vtt" or "whisper"
    detected_language: str = "en"
    speaker_count: int = 0


def _to_seconds(h: str | None, m: str, s: str, ms: str) -> float:
    hours = int(h) if h else 0
    return hours * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def format_mmss(seconds: float) -> str:
    """Format seconds as MM:SS."""
    total = max(0, round(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def parse_vtt_text(content: str) -> TranscriptResult:
    """Parse WebVTT text into structured cues."""
    lines = content.lstrip("\ufeff").splitlines()
    cues: list[Cue] = []
    i = 0
    cue_id = 1
    speakers_seen: set[str] = set()

    while i < len(lines):
        line = lines[i].strip()
        match = _TIMESTAMP_RE.search(line)
        if not match:
            i += 1
            continue

        start_sec = _to_seconds(match.group(1), match.group(2), match.group(3), match.group(4))
        end_sec = _to_seconds(match.group(5), match.group(6), match.group(7), match.group(8))
        i += 1

        text_lines: list[str] = []
        while i < len(lines) and lines[i].strip() != "":
            cleaned = _TAG_RE.sub("", lines[i]).strip()
            if cleaned:
                text_lines.append(cleaned)
            i += 1

        raw_text = " ".join(text_lines).strip()
        if not raw_text:
            continue

        speaker = "UNKNOWN"
        text = raw_text
        if ":" in raw_text:
            prefix, rest = raw_text.split(":", 1)
            candidate = prefix.strip()
            if 1 <= len(candidate) <= 60 and not candidate.lower().startswith("http"):
                speaker = candidate
                text = rest.strip()
                speakers_seen.add(speaker)

        if text:
            cues.append(Cue(cue_id=cue_id, start_sec=start_sec, end_sec=end_sec, speaker=speaker, text=text))
            cue_id += 1

    has_labels = len(speakers_seen) > 0
    return TranscriptResult(
        cues=cues,
        has_speaker_labels=has_labels,
        source="vtt",
        speaker_count=len(speakers_seen),
    )


def parse_vtt_file(path: Path | str) -> TranscriptResult:
    """Read and parse a WebVTT file."""
    content = Path(path).read_text(encoding="utf-8", errors="replace")
    return parse_vtt_text(content)


def pseudonymize_transcript(result: TranscriptResult) -> TranscriptResult:
    """Replace real speaker names with TUTOR, S1, S2... in labels and cue text."""
    if not result.cues or not result.has_speaker_labels:
        return result

    word_counts: dict[str, int] = {}
    first_order: list[str] = []
    for cue in result.cues:
        if cue.speaker == "UNKNOWN":
            continue
        if cue.speaker not in word_counts:
            word_counts[cue.speaker] = 0
            first_order.append(cue.speaker)
        word_counts[cue.speaker] += len(cue.text.split())

    if not word_counts:
        return result

    tutor_name = max(word_counts, key=lambda s: word_counts[s])
    speaker_map: dict[str, str] = {tutor_name: "TUTOR"}
    student_idx = 1
    for spk in first_order:
        if spk != tutor_name:
            speaker_map[spk] = f"S{student_idx}"
            student_idx += 1

    # Build name-part replacements (longest first, minimum 3 chars to avoid common words)
    replacements: list[tuple[re.Pattern[str], str]] = []
    seen_tokens: set[tuple[str, str]] = set()
    for real_name, pseudo in speaker_map.items():
        parts = [real_name] + [p.strip(".,()[]") for p in real_name.split()]
        for part in parts:
            if len(part) >= 3:
                key = (part.lower(), pseudo)
                if key not in seen_tokens:
                    seen_tokens.add(key)
                    replacements.append((re.compile(rf"\b{re.escape(part)}\b", re.IGNORECASE), pseudo))
    replacements.sort(key=lambda item: len(item[0].pattern), reverse=True)

    new_cues: list[Cue] = []
    for cue in result.cues:
        pseudo_speaker = speaker_map.get(cue.speaker, cue.speaker)
        redacted_text = cue.text
        for pattern, pseudo in replacements:
            redacted_text = pattern.sub(pseudo, redacted_text)
        new_cues.append(
            Cue(
                cue_id=cue.cue_id,
                start_sec=cue.start_sec,
                end_sec=cue.end_sec,
                speaker=pseudo_speaker,
                text=redacted_text,
            )
        )

    return TranscriptResult(
        cues=new_cues,
        has_speaker_labels=True,
        source=result.source,
        detected_language=result.detected_language,
        speaker_count=len(speaker_map),
    )


def transcribe_audio_fallback(audio_path: Path | str, model_size: str = "small") -> TranscriptResult:
    """Transcribe audio locally using faster-whisper when no VTT is provided."""
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, info = model.transcribe(str(audio_path), vad_filter=True)
    detected_lang = getattr(info, "language", "en") or "en"

    if detected_lang != "en":
        segments, info = model.transcribe(str(audio_path), vad_filter=True, task="translate")

    cues: list[Cue] = []
    for idx, seg in enumerate(segments, start=1):
        text = seg.text.strip()
        if text:
            cues.append(
                Cue(
                    cue_id=idx,
                    start_sec=float(seg.start),
                    end_sec=float(seg.end),
                    speaker="UNKNOWN",
                    text=text,
                )
            )

    return TranscriptResult(
        cues=cues,
        has_speaker_labels=False,
        source="whisper",
        detected_language=detected_lang,
        speaker_count=0,
    )


def format_transcript_for_judge(result: TranscriptResult) -> str:
    """Format pseudonymized cues as `[cue_id] [mm:ss] SPEAKER: text`."""
    lines = [
        f"[{c.cue_id}] [{format_mmss(c.start_sec)}] {c.speaker}: {c.text}"
        for c in result.cues
    ]
    return "\n".join(lines)
