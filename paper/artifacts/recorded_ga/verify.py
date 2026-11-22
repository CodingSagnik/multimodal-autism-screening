"""Check archived aggregate results and optionally verify a local checkpoint hash."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


ARCHIVE = Path(__file__).resolve().parent
METRICS = ("balanced_accuracy", "macro_f1", "roc_auc", "pr_auc", "sensitivity", "specificity")


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify(checkpoint: Path | None) -> None:
    manifest = read_json(ARCHIVE / "manifest.json")
    for name, record in manifest["archived_text"].items():
        check(digest(ARCHIVE / name) == record["archive_sha256"], f"Archive checksum mismatch for {name}")

    summary = read_json(ARCHIVE / "final_evaluation_metrics.json")
    generation = read_json(ARCHIVE / "generation_010.json")
    with (ARCHIVE / "evolution_log.csv").open(newline="", encoding="utf-8") as file:
        history = list(csv.DictReader(file))
    winner = generation["best_chromosome"]
    ga_record = manifest["ga"]
    check(winner == summary["best_chromosome"], "Saved chromosome differs between archives")
    check(len(generation["population"]) == ga_record["candidate_count_at_final_generation"],
          "Final GA population size differs from the manifest")
    check(generation["generation"] == ga_record["final_generation"] and
          generation["n_generations"] == ga_record["configured_generations_in_ga_checkpoint"],
          "Final GA generation differs from the manifest")
    check([int(row["generation"]) for row in history] == list(range(generation["generation"] + 1)),
          "Evolution history does not cover the recorded generations")
    check(float(history[-1]["best_fitness"]) == winner["fitness"] == ga_record["best_search_fitness"],
          "Final search fitness differs between archives")
    evaluation = manifest["evaluation"]
    check(summary["n_folds"] == evaluation["n_folds_reported_by_summary"] and
          all(summary[key] == evaluation[key] for key in ("mean_balanced_accuracy", "std_balanced_accuracy")),
          "Aggregate evaluation differs from the manifest")

    with (ARCHIVE.parents[1] / "submitted_benchmark.csv").open(newline="", encoding="utf-8") as file:
        article = next(
            row for row in csv.DictReader(file)
            if row["model"] == "Trimodal Late Fusion (GA-Optimized)"
        )
    for metric in METRICS:
        for statistic in ("mean", "std"):
            check(f"{summary[f'{statistic}_{metric}']:.3f}" == article[f"{metric}_{statistic}"],
                  f"Saved {metric} {statistic} differs at Table 3 precision")

    if checkpoint is not None:
        model_record = manifest["model_checkpoint"]
        check(checkpoint.stat().st_size == model_record["bytes"] and digest(checkpoint) == model_record["sha256"],
              "Local model checkpoint differs from the manifest")
        print("Local model checkpoint SHA-256 verified.")
    print(
        f"{manifest['record_id']} archive verified. "
        f"Saved balanced accuracy {summary['mean_balanced_accuracy']:.2%}, "
        f"final population {len(generation['population'])}. "
        "Aggregate GA row agrees with submitted Table 3 at printed precision."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Path to the optional local final_model.pt")
    args = parser.parse_args()
    try:
        verify(args.checkpoint)
    except (OSError, ValueError, KeyError, StopIteration) as error:
        parser.exit(1, f"Provenance verification failed: {error}\n")


if __name__ == "__main__":
    main()
