"""Deterministic scoring, evidence verification, and confidence calculation."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any

from classscore.features_video import SelectedFrame
from classscore.judge import CriterionAssessment, JudgeBatchResult, JudgeOutput
from classscore.transcript import Cue, format_mmss


@dataclass
class VerifiedCriterion:
    """Verified criterion score and timestamped evidence."""

    criterion_id: str
    name: str
    weight: float
    score: int
    assessable: bool
    observation: str
    evidence_quotes: list[str]
    frame_refs: list[str]
    missing_evidence: bool


@dataclass
class AssessmentResult:
    """Final verified assessment result."""

    label: str
    score: float
    confidence: str
    mode: str  # "AI-assisted" or "rule-based, limited"
    provider: str
    assessable_weight_pct: float
    criteria: list[VerifiedCriterion]
    not_assessed: list[str]
    strengths: list[str]
    improvements: list[str]
    signals: dict[str, Any]
    warnings: list[str]
    processing_sec: float = 0.0
    run_labels: list[str] | None = None


def score_to_label(score: float, thresholds: dict[str, float]) -> str:
    """Map unrounded numeric score to Poor, Average, Good, or Excellent."""
    if score < float(thresholds["poor_below"]):
        return "Poor"
    if score < float(thresholds["average_below"]):
        return "Average"
    if score < float(thresholds["good_below"]):
        return "Good"
    return "Excellent"


def _compute_single_run_score(output: JudgeOutput, rubric: dict[str, Any]) -> tuple[float, float]:
    total_weight = 0.0
    weighted_sum = 0.0
    all_weight = sum(float(c["weight"]) for c in rubric["criteria"])
    for c in rubric["criteria"]:
        crit: CriterionAssessment = getattr(output, c["id"])
        if crit.assessable:
            w = float(c["weight"])
            total_weight += w
            weighted_sum += w * (crit.score / 4.0)
    if total_weight <= 0:
        return 0.0, 0.0
    return (weighted_sum / total_weight) * 100.0, (total_weight / max(all_weight, 1.0)) * 100.0


def verify_and_score(
    batch: JudgeBatchResult,
    rubric: dict[str, Any],
    cues: list[Cue],
    frames: list[SelectedFrame],
    signals: dict[str, Any],
) -> AssessmentResult:
    """Verify cited IDs, aggregate multi-run medians, and compute final label & confidence."""
    cue_map = {c.cue_id: c for c in cues}
    frame_map = {f.frame_id: f for f in frames}
    thresholds = rubric["thresholds"]

    run_labels = [
        score_to_label(_compute_single_run_score(out, rubric)[0], thresholds)
        for out in batch.outputs
    ]

    verified_criteria: list[VerifiedCriterion] = []
    not_assessed: list[str] = []
    total_weight = 0.0
    weighted_sum = 0.0
    all_weight = sum(float(c["weight"]) for c in rubric["criteria"])

    for c_meta in rubric["criteria"]:
        cid = c_meta["id"]
        weight = float(c_meta["weight"])
        runs_crit = [getattr(out, cid) for out in batch.outputs]

        assessable_votes = sum(1 for r in runs_crit if r.assessable)
        is_assessable = assessable_votes > (len(runs_crit) / 2.0)

        assessable_scores = [r.score for r in runs_crit if r.assessable] or [r.score for r in runs_crit]
        median_score = round(statistics.median(assessable_scores))
        median_score = max(0, min(4, median_score))

        # Pick the run closest to the median score for observation & evidence
        rep = min(runs_crit, key=lambda r: abs(r.score - median_score))

        valid_cues = [cue_map[i] for i in rep.cue_ids if i in cue_map]
        valid_frames = [frame_map[fid] for fid in rep.frame_ids if fid in frame_map]

        quotes = [
            f"[{c.cue_id}] [{format_mmss(c.start_sec)}] {c.speaker}: {c.text[:160]}"
            for c in valid_cues[:4]
        ]
        f_refs = [f"{f.frame_id} ({f.timestamp_label})" for f in valid_frames[:4]]

        missing_ev = is_assessable and (not batch.used_fallback) and (not quotes and not f_refs)

        if is_assessable:
            total_weight += weight
            weighted_sum += weight * (median_score / 4.0)
        else:
            not_assessed.append(f"{c_meta['name']}: {rep.observation}")

        verified_criteria.append(
            VerifiedCriterion(
                criterion_id=cid,
                name=c_meta["name"],
                weight=weight,
                score=median_score,
                assessable=is_assessable,
                observation=rep.observation,
                evidence_quotes=quotes,
                frame_refs=f_refs,
                missing_evidence=missing_ev,
            )
        )

    final_score = (weighted_sum / total_weight) * 100.0 if total_weight > 0 else 0.0
    assessable_pct = (total_weight / max(all_weight, 1.0)) * 100.0
    final_label = score_to_label(final_score, thresholds)

    # Confidence rules from BUILD_PROMPT.md
    runs_disagree = len(set(run_labels)) > 1
    near_threshold = any(
        abs(final_score - float(thresholds[k])) <= 5.0
        for k in ("poor_below", "average_below", "good_below")
    )

    if batch.used_fallback or assessable_pct < 70.0 or runs_disagree:
        confidence = "Low"
    elif near_threshold:
        confidence = "Medium"
    else:
        confidence = "High"

    rep_out = batch.outputs[0]
    return AssessmentResult(
        label=final_label,
        score=round(final_score, 1),
        confidence=confidence,
        mode="rule-based, limited" if batch.used_fallback else "AI-assisted",
        provider=batch.provider,
        assessable_weight_pct=round(assessable_pct, 1),
        criteria=verified_criteria,
        not_assessed=not_assessed,
        strengths=list(rep_out.strengths[:3]),
        improvements=list(rep_out.improvements[:3]),
        signals=signals,
        warnings=list(batch.warnings),
        run_labels=run_labels,
    )
