from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

from src.data_processing.paper_features import ANNOTATIONS, COHORT, PaperFeatureDataset, sha256
from src.evaluation.benchmark_models import (
    ModelBenchmarkEvaluator,
    UnimodalAudioAdapter,
    UnimodalTextAdapter,
    UnimodalVisionAdapter,
)
from src.models.audio_model import AcousticCNNModel
from src.models.fusion_model import MultimodalAutismClassifier
from src.models.text_model import ClinicalTextMLP
from src.models.vision_model import VisionLandmarkModel
from src.optimization.ga_chromosome import GAChromosome
from src.optimization.genetic_algorithm import GeneticAlgorithmEngine
from src.training.trainer import AutismScreeningTrainer, compute_metrics


GA_MODEL = "Trimodal Late Fusion (GA-Optimized)"
EQUAL_MODEL = "Trimodal Late Fusion (Equal Weights)"
SUBMISSION_TABLE = Path(__file__).resolve().parents[2] / "paper" / "submitted_benchmark.csv"
BASELINES = {
    "Unimodal Vision (3D Landmarks)": "vision",
    "Unimodal Audio (Acoustic CNN)": "audio",
    "Unimodal Text (Whisper ASR)": "text",
    "Bimodal Late Fusion (Vision + Audio)": "bimodal",
    EQUAL_MODEL: "trimodal",
}
SUBMISSION_CHROMOSOME = {
    "w_vision": 1.691, "w_audio": 1.453, "w_text": 0.265, "learning_rate": 4.92e-4,
    "weight_decay": 2.03e-4, "dropout1": 0.475, "dropout2": 0.355,
    "fusion_hidden1": 256, "fusion_hidden2": 64,
}


@dataclass(frozen=True)
class Experiment:
    seed: int = 42
    epochs: int = 25
    batch_size: int = 16
    outer_folds: int = 5
    inner_folds: int = 3
    population: int = 20
    generations: int = 10
    device: str = "auto"


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FoldDataset(Dataset):
    """Normalize each MFCC channel using the training partition only."""

    def __init__(self, dataset: Dataset, train_indices=None, statistics=None):
        self.dataset = dataset
        self.active_ids = dataset.active_ids
        self.labels_map = dataset.labels_map
        if statistics is None:
            audio = torch.stack([dataset[i]["audio"] for i in train_indices]).double()
            self.mean = audio.mean(dim=(0, 2)).float()
            self.std = audio.std(dim=(0, 2), unbiased=False).float()
        else:
            self.mean = torch.tensor(statistics["mean"], dtype=torch.float32)
            self.std = torch.tensor(statistics["std"], dtype=torch.float32)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        audio = (sample["audio"] - self.mean[:, None]) / (self.std[:, None] + 1e-6)
        return {**sample, "audio": audio}

    def statistics(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


def grouped_splits(indices, labels: np.ndarray, groups: np.ndarray, count: int, seed: int):
    indices = np.asarray(indices, dtype=int)
    selected_labels, selected_groups = labels[indices], groups[indices]
    splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
    splits = []
    for train, test in splitter.split(indices, selected_labels, groups=selected_groups):
        train, test = indices[train].tolist(), indices[test].tolist()
        if set(groups[train]) & set(groups[test]):
            raise RuntimeError("A source group crossed a train and test partition.")
        if len(set(labels[train])) != 2 or len(set(labels[test])) != 2:
            raise ValueError("A grouped fold lacks one class. Review the group allocation.")
        splits.append((train, test))
    return splits


def build_model(kind: str, chromosome: GAChromosome):
    if kind == "vision":
        return UnimodalVisionAdapter(VisionLandmarkModel(dropout=0.0, project_embedding=False))
    if kind == "text":
        return UnimodalTextAdapter(ClinicalTextMLP(normalize_hidden_layers=False))
    audio = AcousticCNNModel(normalization_groups=8, pool_third_stage=True, linear_projection=True)
    if kind == "audio":
        return UnimodalAudioAdapter(audio)
    vision = VisionLandmarkModel(dropout=0.0, project_embedding=False)
    text = ClinicalTextMLP(normalize_hidden_layers=False) if kind == "trimodal" else None
    return MultimodalAutismClassifier(
        vision_model=vision, audio_model=audio, text_model=text, use_text=kind == "trimodal",
        fusion_hidden1=chromosome.fusion_hidden1,
        fusion_hidden2=chromosome.fusion_hidden2, dropout1=chromosome.dropout1,
        dropout2=chromosome.dropout2,
    )


def fit(dataset, train, kind, chromosome, experiment, seed):
    set_seed(seed)
    model = build_model(kind, chromosome)
    trainer = AutismScreeningTrainer(
        model=model, dataset=dataset, batch_size=experiment.batch_size,
        num_epochs=experiment.epochs, learning_rate=chromosome.learning_rate,
        weight_decay=chromosome.weight_decay, modality_weights=chromosome.get_modality_weights(),
        device=experiment.device, random_seed=seed, use_weighted_sampler=False,
        cosine_min_lr=1e-6,
    )
    result = trainer.train_one_fold(0, train)
    model.load_state_dict(result["best_model_state_dict"])
    return model, trainer, result["train_losses"]


def calibration(rows, seed=42):
    def squared_error(model_name):
        return {
            row["clip_id"]: ((row["probability"] - row["label"]) ** 2, row["source_group"])
            for row in rows if row["model"] == model_name
        }

    optimized, equal = squared_error(GA_MODEL), squared_error(EQUAL_MODEL)
    if not equal or optimized.keys() != equal.keys():
        raise ValueError("Models must have predictions for the same clips.")
    differences = [optimized[key][0] - equal[key][0] for key in sorted(equal)]
    groups = defaultdict(list)
    for key, (error, group) in optimized.items():
        groups[group].append(error - equal[key][0])

    def paired_pvalue(deltas):
        return float(wilcoxon(deltas).pvalue) if np.any(np.asarray(deltas) != 0.0) else 1.0

    group_differences = np.array([np.mean(groups[group]) for group in sorted(groups)])
    bootstrap = np.random.default_rng(seed).choice(
        group_differences, size=(2000, len(group_differences)), replace=True
    ).mean(axis=1)
    return {
        "clip_count": len(equal), "source_count": len(groups),
        "ga_brier": float(np.mean([value[0] for value in optimized.values()])),
        "equal_brier": float(np.mean([value[0] for value in equal.values()])),
        "clip_level_wilcoxon_p_descriptive": paired_pvalue(differences),
        "source_level_wilcoxon_p": paired_pvalue(group_differences),
        "mean_source_brier_difference_ga_minus_equal": float(group_differences.mean()),
        "source_bootstrap_95_interval": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
    }


def compare_to_submission(summaries, output: Path) -> None:
    with SUBMISSION_TABLE.open(newline="", encoding="utf-8") as source:
        references = list(csv.DictReader(source))
    with output.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["model", "metric", "submitted_table_mean", "new_run_mean", "difference"])
        for row in references:
            model = row["model"]
            for key in row:
                if key.endswith("_mean"):
                    metric = key.removesuffix("_mean")
                    submitted = float(row[key])
                    observed = summaries[model][f"mean_{metric}"]
                    writer.writerow([model, metric, submitted, observed, observed - submitted])


def fit_experiment(dataset, output: Path, experiment: Experiment, *, test_run=False, fit_release=False):
    if min(experiment.epochs, experiment.batch_size, experiment.generations) < 1 or experiment.population < 2:
        raise ValueError("Use positive training settings and a population of at least two.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)
    labels = np.array([dataset.labels_map[clip] for clip in dataset.active_ids])
    groups = np.array(dataset.groups)
    folds = grouped_splits(np.arange(len(dataset)), labels, groups, experiment.outer_folds, experiment.seed)
    metadata = {
        "run_id": str(uuid4()),
        "result_kind": "synthetic_smoke_test" if test_run else "avasd_protocol_reconstruction",
        "experiment": asdict(experiment), "test_run": test_run, "status": "running",
        "data_provenance": getattr(dataset, "provenance", None),
        "platform": platform.platform(), "python": platform.python_version(),
        "source_sha256": {
            path.relative_to(Path(__file__).resolve().parents[1]).as_posix(): sha256(path)
            for path in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))
        },
        "torch_device": str(torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu") if experiment.device == "auto" else experiment.device
        )),
        "cuda": torch.version.cuda,
        "missing_face_detections_by_label": {
            str(label): sum(not bool(dataset[i]["video_mask"].any()) for i in np.flatnonzero(labels == label))
            for label in (0, 1)
        },
        "packages": dict(sorted(
            (distribution.metadata["Name"], distribution.version)
            for distribution in importlib.metadata.distributions()
            if distribution.metadata["Name"]
        )),
        "optimization": {
            "crossover_probability": 0.9, "mutation_probability": 1 / 9, "eta_c": 20, "eta_m": 20,
            "tournament_size": 3, "elitism_count": 2, "fitness": "inner mean balanced accuracy",
            "width_genes": "continuous with round-to-nearest decoding for model construction",
            "lhs_maximin_designs": 8,
            "early_stopping": False, "optimizer": "AdamW", "cosine_min_lr": 1e-6,
            "positive_loss_weight": "n_negative / n_positive",
        },
    }
    write_json(output / "run.json", metadata)
    predictions = []
    model_metrics = defaultdict(list)
    splits = []
    for fold, (train, test) in enumerate(folds, start=1):
        fold_path = output / f"fold_{fold:02d}"
        fold_path.mkdir()
        inner_folds = grouped_splits(train, labels, groups, experiment.inner_folds, experiment.seed + fold)
        inner_datasets = [FoldDataset(dataset, subtrain) for subtrain, _ in inner_folds]
        splits.append({
            "fold": fold, "train": train, "test": test,
            "inner": [{"train": a, "validation": b} for a, b in inner_folds],
        })
        write_json(output / "splits.json", {"ordered_clip_ids": dataset.active_ids, "folds": splits})

        def fitness(chromosome):
            scores = []
            for index, ((subtrain, validation), inner_data) in enumerate(zip(inner_folds, inner_datasets)):
                model, trainer, _ = fit(
                    inner_data, subtrain, "trimodal", chromosome, experiment, experiment.seed + fold * 10 + index
                )
                targets, probabilities = trainer.predict(model, validation)
                scores.append(compute_metrics(targets, probabilities)["balanced_accuracy"])
            chromosome.metadata["inner_balanced_accuracy"] = scores
            return float(np.mean(scores))

        engine = GeneticAlgorithmEngine(
            dataset=dataset, population_size=experiment.population,
            n_generations=experiment.generations, mutation_prob=1 / 9,
            checkpoint_dir=fold_path / "ga", log_dir=fold_path / "ga",
            random_seed=experiment.seed + fold, include_baseline=False, continuous_operators=True,
            lhs_trials=8, fitness_function=fitness,
        )
        winner = engine.evolve()
        fold_data = FoldDataset(dataset, train)
        write_json(fold_path / "audio_normalization.json", fold_data.statistics())
        configurations = [(name, kind, GAChromosome()) for name, kind in BASELINES.items()]
        configurations.append((GA_MODEL, "trimodal", winner))
        for name, kind, chromosome in configurations:
            slug = "ga" if name == GA_MODEL else kind
            model, trainer, losses = fit(
                fold_data, train, kind, chromosome, experiment, experiment.seed + fold
            )
            targets, probabilities = trainer.predict(model, test)
            metrics = compute_metrics(targets, probabilities)
            model_metrics[name].append({"fold": fold, **metrics})
            checkpoint = fold_path / f"{slug}.pt"
            torch.save(model.cpu().state_dict(), checkpoint)
            write_json(fold_path / f"{slug}.json", {
                "model": name, "kind": kind, "chromosome": chromosome.to_dict(),
                "train_loss": losses, "test_metrics": metrics, "checkpoint_sha256": sha256(checkpoint),
            })
            predictions.extend({
                "model": name, "fold": fold, "clip_id": dataset.active_ids[i], "source_group": str(groups[i]),
                "label": int(target), "probability": float(probability),
            } for i, target, probability in zip(test, targets, probabilities))

    for name, values in model_metrics.items():
        model_ids = [row["clip_id"] for row in predictions if row["model"] == name]
        if len(model_ids) != len(dataset) or set(model_ids) != set(dataset.active_ids):
            raise RuntimeError(f"The predictions for {name} do not cover each clip once.")
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    write_json(output / "per_fold_metrics.json", model_metrics)
    write_json(output / "calibration.json", calibration(predictions, experiment.seed))
    data_description = "synthetic clips" if test_run else "AV-ASD clips"
    evaluator = ModelBenchmarkEvaluator(
        dataset, n_folds=experiment.outer_folds, tables_dir=output / "tables", figures_dir=output / "figures",
        evaluation_description=(
            f"{experiment.outer_folds}-fold source-grouped outer cross-validation on {len(dataset)} {data_description}"
        ),
    )
    for name, rows in model_metrics.items():
        summary = {}
        for key in (key for key in rows[0] if key != "fold"):
            values = [row[key] for row in rows]
            summary[f"mean_{key}"] = float(np.mean(values))
            summary[f"std_{key}"] = float(np.std(values))
        evaluator.results[name] = summary
    write_json(output / "metrics.json", evaluator.results)
    evaluator.export_results_tables()
    evaluator.plot_comparative_figures()
    if not test_run:
        from src.evaluation.generate_results import ResultsCompiler
        from src.optimization.run_ga import plot_evolution_telemetry
        compiler = ResultsCompiler(paper_figures_dir=output / "figures", paper_tables_dir=output / "tables")
        compiler.generate_radar_chart()
        compiler.generate_grouped_bar_chart()
        compiler.generate_sensitivity_specificity_tradeoff()
        compiler.generate_ablation_table()
        compare_to_submission(evaluator.results, output / "comparison_to_submission.csv")
        for fold in splits:
            folder = output / f"fold_{fold['fold']:02d}" / "ga"
            plot_evolution_telemetry(folder / "evolution_log.csv", folder)

    if fit_release:
        all_indices = list(range(len(dataset)))
        full = FoldDataset(dataset, all_indices)
        chromosome = GAChromosome.from_dict(SUBMISSION_CHROMOSOME)
        model, _, losses = fit(full, all_indices, "trimodal", chromosome, experiment, experiment.seed)
        torch.save(model.cpu().state_dict(), output / "all_data_model.pt")
        write_json(output / "all_data_model.json", {
            "chromosome": chromosome.to_dict(), "audio_normalization": full.statistics(),
            "train_loss": losses, "role": "new full-cohort fit using the published chromosome",
            "checkpoint_sha256": sha256(output / "all_data_model.pt"),
        })
    metadata["status"] = "complete"
    write_json(output / "run.json", metadata)


class SmokeDataset(Dataset):
    def __init__(self):
        self.active_ids = [f"synthetic_{i:02d}" for i in range(12)]
        self.labels_map = {name: i % 2 for i, name in enumerate(self.active_ids)}
        self.groups = [f"source_{i // 2:02d}" for i in range(len(self.active_ids))]
        rng = torch.Generator().manual_seed(42)
        self.samples = [
            {
                "sample_id": name, "label": torch.tensor(self.labels_map[name]),
                "video": torch.randn(5, 92, 3, generator=rng), "video_mask": torch.ones(5, dtype=torch.bool),
                "audio": torch.randn(40, 33, generator=rng),
                "text": torch.randn(768, generator=rng),
            }
            for name in self.active_ids
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def main():
    parser = argparse.ArgumentParser(description="Run the IEEE Access protocol reconstruction.")
    parser.add_argument("--features", type=Path)
    parser.add_argument("--cohort", type=Path, default=COHORT)
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=Experiment.epochs)
    parser.add_argument("--batch-size", type=int, default=Experiment.batch_size)
    parser.add_argument("--fit-release-model", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        if args.features or args.fit_release_model:
            parser.error("--smoke-test uses synthetic data and produces no release model.")
        torch.set_num_threads(1)
        experiment = Experiment(epochs=1, outer_folds=2, inner_folds=2, population=4, generations=1, device="cpu")
        fit_experiment(SmokeDataset(), args.output, experiment, test_run=True)
    else:
        if args.features is None:
            parser.error("--features is required for an AV-ASD run.")
        dataset = PaperFeatureDataset(args.features, args.cohort, args.annotations)
        if len(dataset) != 171 or sum(dataset.labels_map.values()) != 142:
            parser.error("The paper protocol requires 171 clips and 142 positive labels.")
        experiment = Experiment(epochs=args.epochs, batch_size=args.batch_size, device=args.device)
        fit_experiment(dataset, args.output, experiment, fit_release=args.fit_release_model)


if __name__ == "__main__":
    main()
