"""Run one bounded Kaggle batch and export a resumable benchmark checkpoint."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile


BUNDLE_MARKER = "avasd_kaggle_bundle.json"
STATE_MARKER = "avasd_kaggle_state.json"
CHECKPOINT_NAME = "avasd_kaggle_checkpoint.zip"
TOTAL_CANDIDATES = 4000


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def candidate_count(benchmark):
    return len(list(benchmark.glob("fold_*/*/scored_candidates/*.json")))


def run_until_deadline(command, cwd, env, seconds, benchmark):
    deadline = monotonic() + seconds
    with subprocess.Popen(command, cwd=cwd, env=env) as process:
        while remaining := max(0, deadline - monotonic()):
            try:
                return process.wait(timeout=min(300, remaining))
            except subprocess.TimeoutExpired:
                print(f"Saved {candidate_count(benchmark)}/{TOTAL_CANDIDATES} candidate scores.", flush=True)
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        return None


def pack_checkpoint(root, results, status):
    temporary = results / f"{CHECKPOINT_NAME}.tmp"
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=2) as archive:
        archive.writestr(STATE_MARKER, json.dumps(status, indent=2) + "\n")
        for file in sorted(root.rglob("*")):
            if file.is_file() and file.suffix != ".tmp":
                archive.write(file, file.relative_to(root.parent).as_posix())
    temporary.replace(results / CHECKPOINT_NAME)
    (results / STATE_MARKER).write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")


def frozen_partitions(data, reference, settings):
    if data.active_ids != reference["ordered_clip_ids"]:
        raise ValueError("The cohort ordering differs from the recorded fold manifest.")
    ordered = tuple(range(len(data)))
    labels = [data.labels_map[clip] for clip in data.active_ids]
    recorded = reference["folds"]

    def validate(partitions, inputs, count):
        visited = []
        valid = set(inputs)
        if len(partitions) != count:
            raise ValueError("The recorded split count differs from the planned protocol.")
        for train, test in partitions:
            combined = train + test
            if len(combined) != len(inputs) or set(combined) != valid:
                raise ValueError("A recorded split has missing or duplicate clip indices.")
            if {data.groups[i] for i in train} & {data.groups[i] for i in test}:
                raise ValueError("A source recording crosses a recorded split.")
            if {labels[i] for i in train} != {0, 1} or {labels[i] for i in test} != {0, 1}:
                raise ValueError("A recorded split is missing a class.")
            visited.extend(test)
        if sorted(visited) != sorted(inputs):
            raise ValueError("The recorded test partitions do not cover each input exactly once.")
        return partitions

    outer = validate([(part["train"], part["test"]) for part in recorded], ordered, settings.outer_folds)
    planned = {(ordered, settings.outer_folds, settings.seed): outer}
    for number, part in enumerate(recorded, 1):
        train = tuple(part["train"])
        inner = [(split["train"], split["validation"]) for split in part["inner"]]
        planned[(train, settings.inner_folds, settings.seed + number)] = validate(inner, train, settings.inner_folds)
    return planned


def load_benchmark(bundle):
    from src.data_processing.paper_features import PaperFeatureDataset
    from src.evaluation.paper_protocol import Experiment

    paths = read_json(bundle / BUNDLE_MARKER)["paths"]
    data = PaperFeatureDataset(*(bundle / paths[key] for key in ("features", "cohort", "annotations")))
    if len(data) != 171 or sum(data.labels_map.values()) != 142:
        raise ValueError("The Kaggle input must match the revised 171-clip cohort.")
    settings = Experiment(device="cuda")
    return data, settings, frozen_partitions(data, read_json(bundle / paths["splits"]), settings)


def train_worker(bundle, benchmark, resume):
    from src.evaluation import paper_protocol

    data, settings, planned = load_benchmark(bundle)

    def use_frozen_splits(indices, labels, groups, count, seed):
        return planned[(tuple(indices), count, seed)]

    # The standalone GPU worker uses the original verified splits regardless of sklearn's splitter version.
    paper_protocol.grouped_splits = use_frozen_splits
    paper_protocol.fit_experiment(data, benchmark, settings, resume=resume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--hours", type=float, default=9.0)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--resume", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 0 < args.hours <= 10.5:
        parser.error("The batch limit must be above zero and at most 10.5 hours.")

    bundle = Path.cwd()
    if args.worker:
        train_worker(bundle, args.results, args.resume)
        return

    bundle = Path(__file__).resolve().parents[2]
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ["MPLBACKEND"] = "Agg"
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Select GPU T4 x2 to run the benchmark.")
    if (args.results / CHECKPOINT_NAME).exists():
        raise FileExistsError("Use a new Kaggle batch session for each checkpoint.")
    manifest = read_json(bundle / BUNDLE_MARKER)
    for name, expected in manifest["sha256"].items():
        if hashlib.sha256((bundle / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"An attached input file failed its checksum: {name}")
    load_benchmark(bundle)
    print(f"Verified the input files and the original five outer and 15 inner splits. Device {torch.cuda.get_device_name()}.",
          flush=True)
    if args.preflight_only:
        return

    args.results.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="avasd-kaggle-") as work:
        benchmark = Path(work) / "benchmark"
        command = [
            sys.executable, "-B", "-u", "-m", "src.evaluation.kaggle_benchmark_runner",
            "--worker", "--results", str(benchmark),
        ]
        if args.prior is not None:
            prior = read_json(args.prior / STATE_MARKER)
            if prior["bundle_id"] != manifest["bundle_id"]:
                raise ValueError("The checkpoint belongs to a different benchmark bundle.")
            previous_run = read_json(args.prior / "benchmark" / "run.json")
            if previous_run["run_id"] != prior["run_id"] or previous_run["torch_device"] != "cuda":
                raise ValueError("The checkpoint does not match the saved Kaggle GPU run.")
            if previous_run["status"] == "complete":
                raise ValueError("The attached checkpoint already contains the finished benchmark.")
            shutil.copytree(args.prior / "benchmark", benchmark)
            command.append("--resume")
            print(f"Resuming with {prior['completed_candidates']} scored candidates.", flush=True)

        exit_code = run_until_deadline(command, bundle, os.environ.copy(), args.hours * 3600, benchmark)
        if not (benchmark / "run.json").is_file():
            raise RuntimeError("Training stopped before a checkpoint was written. See the cell log.")
        run = read_json(benchmark / "run.json")
        if exit_code:
            if args.prior is not None:
                print("The benchmark stopped with an error. Keep the previous checkpoint and share the log.", flush=True)
            raise RuntimeError(f"The benchmark exited with code {exit_code}. See the cell log.")
        candidates = candidate_count(benchmark)
        complete = run["status"] == "complete"
        if (complete and candidates != TOTAL_CANDIDATES) or (exit_code == 0 and not complete):
            raise RuntimeError("Training completed with unexpected benchmark status or candidate count.")
        status = {
            "bundle_id": manifest["bundle_id"], "run_id": run["run_id"],
            "status": "complete" if complete else "checkpoint_saved",
            "completed_candidates": candidates, "total_candidates": TOTAL_CANDIDATES,
        }
        pack_checkpoint(benchmark, args.results, status)
        print(f"{status['status']} | {candidates}/{TOTAL_CANDIDATES} candidates | {CHECKPOINT_NAME}", flush=True)


if __name__ == "__main__":
    main()
