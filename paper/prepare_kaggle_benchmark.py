"""Build the private Kaggle input archive from the locally verified features and folds."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
FEATURES = "runs/revised-features"
COHORT = "paper/av_asd_cohort.csv"
ANNOTATIONS = "data/raw/AV-ASD_repo/dataset/csvs/dataset.csv"
SPLITS = "fold_reference.json"
RUNNER = "src/evaluation/kaggle_benchmark_runner.py"
SOURCE_MODULES = (
    "src/__init__.py",
    "src/data_processing/multimodal_dataset.py",
    "src/data_processing/paper_features.py",
    "src/evaluation/benchmark_models.py",
    "src/evaluation/paper_protocol.py",
    "src/evaluation/paper_statistics.py",
    "src/models/__init__.py",
    "src/models/audio_model.py",
    "src/models/fusion_model.py",
    "src/models/text_model.py",
    "src/models/vision_model.py",
    "src/optimization/ga_chromosome.py",
    "src/optimization/genetic_algorithm.py",
    "src/optimization/run_ga.py",
    "src/training/__init__.py",
    "src/training/trainer.py",
)


def prepare(output):
    split_path = ROOT / "runs/revised-benchmark/splits.json"
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    features_path = ROOT / FEATURES / "provenance.json"
    features = json.loads(features_path.read_text(encoding="utf-8"))
    ids = features["feature_sha256"]
    if len(ids) != 171 or set(splits["ordered_clip_ids"]) != set(ids):
        raise ValueError("The feature and split manifests must cover the same 171 clips.")
    paths = {
        **{name: ROOT / name for name in (*SOURCE_MODULES, COHORT, ANNOTATIONS, "paper/submitted_benchmark.csv")},
        **{f"{FEATURES}/{clip}.npz": ROOT / FEATURES / f"{clip}.npz" for clip in ids},
        f"{FEATURES}/provenance.json": features_path,
        SPLITS: split_path,
        RUNNER: ROOT / "paper/kaggle_benchmark_runner.py",
    }
    payload = {name: source.read_bytes() for name, source in paths.items()}
    for package in ("data_processing", "evaluation", "optimization"):
        # The benchmark imports prepared tensors and needs none of the optional extraction front ends.
        payload[f"src/{package}/__init__.py"] = b'"""Prepared-feature benchmark package."""\n'
    checks = {name: hashlib.sha256(data).hexdigest() for name, data in payload.items()}
    if checks[COHORT] != features["cohort_sha256"] or checks[ANNOTATIONS] != features["annotations_sha256"]:
        raise ValueError("The supplied annotation files differ from the feature provenance.")
    if any(checks[f"{FEATURES}/{clip}.npz"] != digest for clip, digest in ids.items()):
        raise ValueError("One or more feature files differ from the feature provenance.")
    manifest = {
        "bundle_id": hashlib.sha256(json.dumps(checks, sort_keys=True).encode()).hexdigest(),
        "paths": {"features": FEATURES, "cohort": COHORT, "annotations": ANNOTATIONS, "splits": SPLITS},
        "sha256": checks,
    }
    payload["avasd_kaggle_bundle.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name, data in sorted(payload.items()):
            archive.writestr(name, data)
    with ZipFile(output) as archive:
        if archive.testzip():
            raise ValueError("The generated Kaggle archive is damaged.")
    print(f"{output.name} | 171 feature files | {output.stat().st_size / 1024**2:.2f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args().output)
