"""Local dataset evaluation and leave-one-out calibration report.

Only this module reads dataset folder names as expected labels.
Never prints dialogue, transcript text, or real speaker names.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from classscore.config import Settings, load_rubric
from classscore.ingest import discover_dataset
from classscore.pipeline import assess_recording
from classscore.scoring import score_to_label

_FOLDER_TO_EXPECTED = {
    "excellent": "Excellent",
    "good": "Good",
    "average": "Average",
    "weak": "Poor",
}


def evaluate_dataset(data_dir: Path | str, use_cache: bool = True) -> int:
    """Run all recordings in data_dir and print numeric/status summary only."""
    cfg = Settings.from_env()
    rubric = load_rubric(cfg.rubric_path)
    samples = discover_dataset(data_dir)
    if not samples:
        print(f"No samples found in {data_dir}")
        return 1

    print(f"Found {len(samples)} samples in {data_dir}")
    print(f"{'Sample':<24} {'Expected':<14} {'Predicted':<12} {'Score':>7} {'Conf':<8} {'Time(s)':>8} {'Mode'}")
    print("-" * 92)

    labeled_results: list[tuple[str, str, float]] = []
    quality_issues: list[tuple[str, str, float]] = []

    for sample in samples:
        expected = _FOLDER_TO_EXPECTED.get(sample.folder_label.lower(), sample.folder_label)
        res = assess_recording(
            video_path=sample.video_path,
            vtt_path=sample.vtt_path,
            settings=cfg,
            use_cache=use_cache,
        )
        pred = res["label"]
        score = float(res["score"])
        conf = res["confidence"]
        sec = float(res["processing_sec"])
        mode = res["mode"]
        print(f"{sample.sample_id:<24} {expected:<14} {pred:<12} {score:>7.1f} {conf:<8} {sec:>8.1f} {mode}")

        if sample.folder_label.lower() in _FOLDER_TO_EXPECTED:
            labeled_results.append((sample.sample_id, expected, score))
        elif sample.folder_label.lower() == "quality issue":
            quality_issues.append((sample.sample_id, pred, score))

    if labeled_results:
        thresholds = rubric["thresholds"]
        exact_matches = sum(1 for _, exp, sc in labeled_results if score_to_label(sc, thresholds) == exp)
        print("\nKnown-sample consistency (rubric derived from these classes; not general accuracy):")
        print(f"  Matches: {exact_matches}/{len(labeled_results)}")
        for sid, exp, sc in labeled_results:
            pred = score_to_label(sc, thresholds)
            if pred != exp:
                print(f"  Miss: {sid} expected={exp} predicted={pred} score={sc:.1f}")

    if quality_issues:
        print("\nQuality-issue samples (reported separately):")
        for sid, pred, sc in quality_issues:
            print(f"  {sid}: predicted={pred} score={sc:.1f}")

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Class Quality Assessor on local dataset.")
    parser.add_argument("data_dir", nargs="?", default="./data", help="Path to dataset directory")
    parser.add_argument("--no-cache", action="store_true", help="Disable disk cache")
    args = parser.parse_args(argv)
    return evaluate_dataset(args.data_dir, use_cache=not args.no_cache)


if __name__ == "__main__":
    sys.exit(main())
