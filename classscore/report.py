"""Report formatting (Markdown + JSON) for AssessmentResult."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from classscore.scoring import AssessmentResult


def to_json_dict(result: AssessmentResult) -> dict[str, Any]:
    """Convert AssessmentResult to a JSON-serializable dictionary."""
    return asdict(result)


def format_markdown_report(result: AssessmentResult) -> str:
    """Render a human-readable Markdown assessment report."""
    lines = [
        f"## Assessment: **{result.label}** ({result.score:.1f} / 100)",
        f"- **Confidence:** {result.confidence} | **Mode:** `{result.mode}` ({result.provider})",
        f"- **Assessable Rubric Weight:** {result.assessable_weight_pct:.1f}% | **Processing Time:** {result.processing_sec:.1f}s",
        "",
    ]

    if result.warnings:
        lines.append("### Warnings")
        for w in result.warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.append("### Strengths")
    for s in result.strengths:
        lines.append(f"- {s}")
    lines.append("")

    lines.append("### Improvements")
    for imp in result.improvements:
        lines.append(f"- {imp}")
    lines.append("")

    lines.append("### Rubric Breakdown")
    for c in result.criteria:
        status = f"**{c.score}/4**" if c.assessable else "_Not assessed_"
        flag = " *(no evidence cited)*" if c.missing_evidence else ""
        lines.append(f"- **{c.name}** (weight {c.weight:.0f}%): {status}{flag} — {c.observation}")
        for q in c.evidence_quotes:
            lines.append(f"  - Quote: `{q}`")
        if c.frame_refs:
            lines.append(f"  - Frames: {', '.join(c.frame_refs)}")
    lines.append("")

    if result.not_assessed:
        lines.append("### Not Assessed")
        for item in result.not_assessed:
            lines.append(f"- {item}")
        lines.append("")

    return "\n".join(lines)
