"""Validate blind speech reviews and record agreement for the presampled audit."""

import argparse
import csv
import itertools
import json
import wave
from collections import Counter
from pathlib import Path

from src.data_processing.paper_features import (
    ANNOTATIONS, AUDIO_RATE, COHORT, WINDOW_SECONDS, read_cohort, read_reviewed_intervals, sha256,
)


REVIEW_COLUMNS = ("clip_id", "start_seconds", "end_seconds", "status")
REVIEW_DIR = Path("runs/speech_review")
AUDIT_SAMPLE = REVIEW_DIR / "double_review.csv"


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != REVIEW_COLUMNS:
            raise ValueError(f"Unexpected worksheet columns in {path}.")
        return list(reader)


def checked_review(path, cohort_ids, audio_dir):
    rows = load_csv(path)
    clip_ids = {row["clip_id"] for row in rows}
    if extra := clip_ids - cohort_ids:
        raise ValueError(f"Unknown cohort clip IDs in {path}: {sorted(extra)}")
    statuses = {}
    intervals = read_reviewed_intervals(path, clip_ids, statuses=statuses)
    for clip_id, spans in intervals.items():
        with wave.open(str(audio_dir / f"{clip_id}.wav"), "rb") as wav:
            duration = min(WINDOW_SECONDS, wav.getnframes() / wav.getframerate())
        if any(end > duration + 1 / AUDIO_RATE for _, end in spans):
            raise ValueError(f"A marked interval ends beyond the recording in {path}: {clip_id}")
    return rows, intervals, statuses


def interval_iou(first, second):
    overlap = sum(max(0.0, min(b, d) - max(a, c)) for (a, b), (c, d) in itertools.product(first, second))
    union = sum(b - a for a, b in first + second) - overlap
    return overlap / union if union else None


def audit(primary, independent, sample, cohort_path, annotations, audio_dir, output):
    cohort = read_cohort(cohort_path, annotations)
    labels = {row["clip_id"]: row["label"] for row in cohort}
    sample_rows = load_csv(sample)
    sample_ids = {row["clip_id"] for row in sample_rows}
    if not sample_ids or sample_ids - labels.keys() or len(sample_ids) != len(sample_rows):
        raise ValueError("The presampled audit worksheet must contain distinct cohort clips.")

    primary_rows, a, primary_status = checked_review(primary, labels.keys(), audio_dir)
    _, b, independent_status = checked_review(independent, labels.keys(), audio_dir)
    evaluated = sorted(sample_ids & a.keys() & b.keys())
    counts = Counter((bool(a[clip]), bool(b[clip])) for clip in evaluated)
    n = len(evaluated)
    agreement = (counts[True, True] + counts[False, False]) / n if n else None
    marginal_a = sum(counts[True, right] for right in (True, False)) / n if n else None
    marginal_b = sum(counts[left, True] for left in (True, False)) / n if n else None
    expected = (marginal_a * marginal_b + (1 - marginal_a) * (1 - marginal_b)) if n else None
    kappa = (agreement - expected) / (1 - expected) if n and expected < 1 else None
    shared_positive = [clip for clip in evaluated if a[clip] and b[clip]]
    overlaps = [interval_iou(a[clip], b[clip]) for clip in shared_positive]

    issues = [(clip, "missing_primary") for clip in sorted(labels.keys() - a.keys())]
    issues += [(clip, "missing_independent") for clip in sorted(sample_ids - b.keys())]
    for clip in sorted(a.keys() & b.keys()):
        if a[clip] != b[clip]:
            issues.append((clip, "different_intervals"))
        elif primary_status[clip] != independent_status[clip]:
            issues.append((clip, "different_unavailable_reason"))

    primary_missing = len(labels) - len(a)
    unresolved_intervals = sum(kind == "different_intervals" for _, kind in issues)
    ready = not (primary_missing or sample_ids - b.keys() or unresolved_intervals)
    stats = {
        "cohort_clips": len(labels), "primary_reviewed_clips": len(a),
        "primary_with_usable_speech": sum(bool(spans) for spans in a.values()),
        "primary_reviewed_by_behavior_label": {
            str(label): {"reviewed": sum(labels[clip] == label for clip in a),
                         "with_usable_speech": sum(labels[clip] == label and bool(spans) for clip, spans in a.items())}
            for label in (0, 1)
        },
        "primary_reason_counts": dict(Counter(primary_status.values())),
        "audit_sample_size": len(sample_ids), "audit_evaluated": n,
        "independent_extra_clips": len(b.keys() - sample_ids),
        "both_usable": counts[True, True], "primary_only_usable": counts[True, False],
        "independent_only_usable": counts[False, True], "neither_usable": counts[False, False],
        "usable_speech_agreement": agreement, "cohen_kappa": kappa,
        "status_agreement_count": sum(primary_status[clip] == independent_status[clip] for clip in evaluated),
        "interval_iou_n": len(overlaps), "mean_interval_iou": sum(overlaps) / len(overlaps) if overlaps else None,
        "missing_primary": primary_missing, "unresolved_intervals": unresolved_intervals,
        "unavailable_reason_disagreements": sum(kind == "different_unavailable_reason" for _, kind in issues),
        "unavailable_reason_policy": "retain primary reason when both reviewers selected no usable interval",
        "ready_for_feature_extraction": bool(ready),
        "source_sha256": {name: sha256(path) for name, path in (("primary", primary), ("independent", independent),
                                                               ("sample", sample), ("cohort", cohort_path))},
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "agreement.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    with (output / "review_differences.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["clip_id", "difference", "primary_status", "independent_status", "primary_intervals", "independent_intervals"])
        for clip, kind in issues:
            writer.writerow([clip, kind, primary_status.get(clip, ""), independent_status.get(clip, ""),
                             json.dumps(a.get(clip, [])), json.dumps(b.get(clip, []))])
    if ready:
        with (output / "reviewed_speech_intervals.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=REVIEW_COLUMNS)
            writer.writeheader()
            writer.writerows(primary_rows)
    print(f"Primary review: {len(a)}/{len(labels)}. Independent audit: {n}/{len(sample_ids)} paired clips.")
    print(f"Both usable: {counts[True, True]}. Neither usable: {counts[False, False]}. Ready: {bool(ready)}.")


def main():
    primary, independent = Path("primary_review.csv"), Path("independent_review.csv")
    review_dir = REVIEW_DIR
    if all(path.is_file() for path in (primary, independent)) and not any(
        (REVIEW_DIR / path).exists() for path in (primary, independent)
    ):
        review_dir = Path(".")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=review_dir / primary)
    parser.add_argument("--independent", type=Path, default=review_dir / independent)
    parser.add_argument("--sample", type=Path, default=AUDIT_SAMPLE)
    parser.add_argument("--cohort", type=Path, default=COHORT)
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS)
    parser.add_argument("--raw-audio", type=Path, default=Path("data/raw/audio"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.primary, args.independent, args.sample, args.cohort, args.annotations, args.raw_audio, args.output)


if __name__ == "__main__":
    main()
