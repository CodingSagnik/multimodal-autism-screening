"""
src/evaluation/benchmark_models.py

Empirical Benchmarking Module for Multimodal Early Autism Screening (Phase 4).
Performs standardized 5-fold cross-validation comparison across:
1. Unimodal Vision Baseline (MediaPipe 3D Landmarks -> BiLSTM -> Attention)
2. Unimodal Audio Baseline (Standardized MFCCs -> 2D CNN)
3. Unimodal Text Baseline (Whisper ASR + DistilBERT -> Regularized MLP)
4. Bimodal Audiovisual Late Fusion (Vision + Audio)
5. Trimodal Late Fusion (Unweighted Baseline: w_v=1, w_a=1, w_t=1)
6. Trimodal Late Fusion (GA-Optimized Modality Weights & Hyperparameters)

Exports publication-grade LaTeX, Markdown, CSV tables, and comparative visualization figures.
"""

import argparse
import copy
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Ensure project root in sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.data_processing.multimodal_dataset import MultimodalAutismDataset
from src.models.audio_model import AcousticCNNModel
from src.models.fusion_model import MultimodalAutismClassifier
from src.models.text_model import ClinicalTextMLP
from src.models.vision_model import VisionLandmarkModel
from src.optimization.ga_chromosome import GAChromosome
from src.training.trainer import AutismScreeningTrainer

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ==============================================================================
# Model Adapters for Uniform Benchmark Interface
# ==============================================================================

class UnimodalVisionAdapter(nn.Module):
    """Wraps VisionLandmarkModel to conform to the multimodal training API."""
    def __init__(self, model: Optional[VisionLandmarkModel] = None):
        super().__init__()
        self.model = model if model is not None else VisionLandmarkModel(embedding_dim=128)

    def forward(
        self,
        video: torch.Tensor,
        audio: Optional[torch.Tensor] = None,
        text: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
        modality_weights: Optional[Any] = None,
    ) -> torch.Tensor:
        return self.model(video, return_features=False, mask=video_mask)


class UnimodalAudioAdapter(nn.Module):
    """Wraps AcousticCNNModel to conform to the multimodal training API."""
    def __init__(self, model: Optional[AcousticCNNModel] = None):
        super().__init__()
        self.model = model if model is not None else AcousticCNNModel(embedding_dim=128)

    def forward(
        self,
        video: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
        text: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
        modality_weights: Optional[Any] = None,
    ) -> torch.Tensor:
        if audio is None:
            raise ValueError("Audio tensor is required for UnimodalAudioAdapter")
        return self.model(audio, return_features=False)


class UnimodalTextAdapter(nn.Module):
    """Wraps ClinicalTextMLP to conform to the multimodal training API."""
    def __init__(self, model: Optional[ClinicalTextMLP] = None):
        super().__init__()
        self.model = model if model is not None else ClinicalTextMLP(embedding_dim=64)

    def forward(
        self,
        video: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
        text: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
        modality_weights: Optional[Any] = None,
    ) -> torch.Tensor:
        if text is None:
            raise ValueError("Text tensor is required for UnimodalTextAdapter")
        return self.model(text, return_features=False)


# ==============================================================================
# Benchmark Evaluator Engine
# ==============================================================================

class ModelBenchmarkEvaluator:
    """
    Evaluates unimodal, bimodal, and trimodal late fusion screening models
    via standardized stratified cross-validation.
    """

    def __init__(
        self,
        dataset: MultimodalAutismDataset,
        n_folds: int = 5,
        num_epochs: int = 35,
        batch_size: int = 16,
        random_seed: int = 42,
        tables_dir: Optional[Union[str, Path]] = None,
        figures_dir: Optional[Union[str, Path]] = None,
        device: str = "auto",
        evaluation_description: Optional[str] = None,
        behavior_labels: bool = False,
    ):
        self.dataset = dataset
        self.n_folds = n_folds
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.random_seed = random_seed
        self.device = device
        self.behavior_labels = behavior_labels
        self.evaluation_description = evaluation_description or (
            f"{n_folds}-fold stratified cross-validation on {len(dataset)} aligned clips"
        )

        if tables_dir is None or figures_dir is None:
            output = Path("runs") / f"legacy-benchmark-{uuid4()}"
            tables_dir = output / "tables" if tables_dir is None else tables_dir
            figures_dir = output / "figures" if figures_dir is None else figures_dir
        self.tables_dir = Path(tables_dir)
        self.figures_dir = Path(figures_dir)
        self.tables_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)

        self.results: Dict[str, Dict[str, Any]] = {}

    def run_benchmark(
        self,
        ga_chromosome_path: Optional[Union[str, Path]] = Path("models/ga_checkpoints/best_chromosome.json"),
    ) -> Dict[str, Dict[str, Any]]:
        """
        Executes stratified cross-validation across all 6 model configurations.
        """
        if ga_chromosome_path is None:
            raise ValueError("Supply a GA chromosome from an actual optimization run.")
        ga_path = Path(ga_chromosome_path)
        with ga_path.open(encoding="utf-8") as source:
            chrom = GAChromosome.from_dict(json.load(source))
        logger.info("=" * 70)
        logger.info(f"Executing {self.n_folds}-Fold Cross-Validation Empirical Benchmark")
        logger.info("=" * 70)

        # 1. Unimodal Vision Baseline
        logger.info("\n[1/6] Evaluating Unimodal Vision Baseline (Landmarks -> BiLSTM)...")
        vision_model = UnimodalVisionAdapter()
        trainer_vision = AutismScreeningTrainer(
            model=vision_model,
            dataset=self.dataset,
            n_folds=self.n_folds,
            num_epochs=self.num_epochs,
            batch_size=self.batch_size,
            learning_rate=1e-3,
            weight_decay=1e-4,
            random_seed=self.random_seed,
            device=self.device,
        )
        self.results["Unimodal Vision (3D Landmarks)"] = trainer_vision.run_cv()

        # 2. Unimodal Audio Baseline
        logger.info("\n[2/6] Evaluating Unimodal Audio Baseline (MFCCs -> 2D CNN)...")
        audio_model = UnimodalAudioAdapter()
        trainer_audio = AutismScreeningTrainer(
            model=audio_model,
            dataset=self.dataset,
            n_folds=self.n_folds,
            num_epochs=self.num_epochs,
            batch_size=self.batch_size,
            learning_rate=1e-3,
            weight_decay=1e-4,
            random_seed=self.random_seed,
            device=self.device,
        )
        self.results["Unimodal Audio (Acoustic CNN)"] = trainer_audio.run_cv()

        # 3. Unimodal Text Baseline
        logger.info("\n[3/6] Evaluating Unimodal Text Baseline (Whisper ASR -> DistilBERT MLP)...")
        text_model = UnimodalTextAdapter()
        trainer_text = AutismScreeningTrainer(
            model=text_model,
            dataset=self.dataset,
            n_folds=self.n_folds,
            num_epochs=self.num_epochs,
            batch_size=self.batch_size,
            learning_rate=1e-3,
            weight_decay=1e-4,
            random_seed=self.random_seed,
            device=self.device,
        )
        self.results["Unimodal Text (Whisper ASR)"] = trainer_text.run_cv()

        # 4. Bimodal Audiovisual Late Fusion (Vision + Audio)
        logger.info("\n[4/6] Evaluating Bimodal Audiovisual Late Fusion (Vision + Audio)...")
        bimodal_model = MultimodalAutismClassifier(use_text=False)
        trainer_bimodal = AutismScreeningTrainer(
            model=bimodal_model,
            dataset=self.dataset,
            n_folds=self.n_folds,
            num_epochs=self.num_epochs,
            batch_size=self.batch_size,
            learning_rate=1e-3,
            weight_decay=1e-4,
            random_seed=self.random_seed,
            device=self.device,
        )
        self.results["Bimodal Late Fusion (Vision + Audio)"] = trainer_bimodal.run_cv()

        # 5. Trimodal Late Fusion (Default Equal Weights)
        logger.info("\n[5/6] Evaluating Trimodal Late Fusion (Unweighted Baseline)...")
        trimodal_default = MultimodalAutismClassifier(use_text=True)
        trainer_default = AutismScreeningTrainer(
            model=trimodal_default,
            dataset=self.dataset,
            n_folds=self.n_folds,
            num_epochs=self.num_epochs,
            batch_size=self.batch_size,
            learning_rate=1e-3,
            weight_decay=1e-4,
            modality_weights=(1.0, 1.0, 1.0),
            random_seed=self.random_seed,
            device=self.device,
        )
        self.results["Trimodal Late Fusion (Equal Weights)"] = trainer_default.run_cv()

        # 6. Trimodal Late Fusion (GA-Optimized)
        logger.info("\n[6/6] Evaluating Trimodal Late Fusion (GA-Optimized Architecture & Weights)...")
        logger.info(f"  Loaded GA Chromosome from {ga_path}")
        logger.info(f"  Weights: V={chrom.w_vision:.2f}, A={chrom.w_audio:.2f}, T={chrom.w_text:.2f}")

        ga_model = chrom.build_model()
        trainer_ga = AutismScreeningTrainer(
            model=ga_model,
            dataset=self.dataset,
            n_folds=self.n_folds,
            num_epochs=self.num_epochs,
            batch_size=self.batch_size,
            learning_rate=chrom.learning_rate,
            weight_decay=chrom.weight_decay,
            modality_weights=chrom.get_modality_weights(),
            random_seed=self.random_seed,
            device=self.device,
        )
        self.results["Trimodal Late Fusion (GA-Optimized)"] = trainer_ga.run_cv()

        # Export all formats
        self.export_results_tables()
        self.plot_comparative_figures()

        return self.results

    def export_results_tables(self) -> None:
        """
        Exports model comparison results to JSON, CSV, Markdown, and publication LaTeX tables.
        """
        metrics_order = [
            ("mean_balanced_accuracy", "std_balanced_accuracy", "Bal. Acc"),
            ("mean_macro_f1", "std_macro_f1", "Macro F1"),
            ("mean_roc_auc", "std_roc_auc", "ROC-AUC"),
            ("mean_pr_auc", "std_pr_auc", "PR-AUC"),
            ("mean_sensitivity", "std_sensitivity", "Sensitivity" if self.behavior_labels else "Sensitivity (ASD)"),
            ("mean_specificity", "std_specificity", "Specificity" if self.behavior_labels else "Specificity (Ctrl)"),
        ]

        summary_rows = []
        raw_json_dict = {}

        for model_name, res in self.results.items():
            row = {"Model Architecture": model_name}
            raw_json_dict[model_name] = {}
            for mean_key, std_key, col_name in metrics_order:
                mean_val = res.get(mean_key, 0.0)
                std_val = res.get(std_key, 0.0)
                row[col_name] = f"{mean_val:.3f} \u00b1 {std_val:.3f}"
                raw_json_dict[model_name][col_name] = {"mean": mean_val, "std": std_val}
            summary_rows.append(row)

        df = pd.DataFrame(summary_rows)

        # 1. Save JSON
        json_path = self.tables_dir / "model_comparison.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(raw_json_dict, f, indent=2)
        logger.info(f"Saved benchmark JSON to {json_path}")

        # 2. Save CSV
        csv_path = self.tables_dir / "model_comparison.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"Saved benchmark CSV to {csv_path}")

        # 3. Save Markdown Table
        md_path = self.tables_dir / "model_comparison.md"
        headers = list(df.columns)
        md_lines = [
            "# Empirical benchmark of behavior recognition models\n" if self.behavior_labels else
            "# Empirical Benchmark: Unimodal vs. Multimodal Screening Models\n",
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join([":---" if i == 0 else ":---:" for i in range(len(headers))]) + " |",
        ]
        for _, r in df.iterrows():
            md_lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
        md_lines.append(f"\n*Evaluation used {self.evaluation_description}.*\n")

        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines))
        logger.info(f"Saved benchmark Markdown to {md_path}")

        # 4. Save Publication-Grade LaTeX Table
        latex_path = self.tables_dir / "model_comparison.tex"
        latex_str = self._generate_latex_table(summary_rows)
        with open(latex_path, "w", encoding="utf-8") as f:
            f.write(latex_str)
        logger.info(f"Saved benchmark LaTeX table to {latex_path}")

    def _generate_latex_table(self, rows: List[Dict[str, str]]) -> str:
        """Generates formal booktabs LaTeX table code."""
        latex_lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Empirical performance comparison. Evaluation used "
            + self.evaluation_description + r". Results are mean $\pm$ standard deviation.}",
            r"\label{tab:model_benchmark}",
            r"\small",
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"\textbf{Architecture Configuration} & \textbf{Bal. Acc $\uparrow$} & \textbf{Macro F1 $\uparrow$} & \textbf{ROC-AUC $\uparrow$} & \textbf{PR-AUC $\uparrow$} & \textbf{Sens. (ASD) $\uparrow$} & \textbf{Spec. (Ctrl) $\uparrow$} \\",
            r"\midrule",
        ]
        if self.behavior_labels:
            latex_lines[-2] = latex_lines[-2].replace("Sens. (ASD)", "Sensitivity").replace("Spec. (Ctrl)", "Specificity")

        for row in rows:
            latex_lines.append(" & ".join(row.values()).replace(" ± ", r" $\pm$ ") + r" \\")

        latex_lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ])
        return "\n".join(latex_lines) + "\n"

    def plot_comparative_figures(self) -> None:
        """
        Plots comparative bar charts showing metric progression from unimodal to GA trimodal.
        """
        names = list(self.results.keys())
        if self.behavior_labels:
            short_names = [name.replace("Unimodal ", "").replace("Trimodal Late Fusion ", "")
                           .replace("Bimodal Late Fusion ", "").replace(" (", "\n(") for name in names]
        else:
            short_names = ["Vision (V)", "Audio (A)", "Text (T)", "Bimodal (V+A)", "Trimodal (Eq)", "GA-Trimodal*"]

        bal_accs = [self.results[n].get("mean_balanced_accuracy", 0.0) for n in names]
        bal_stds = [self.results[n].get("std_balanced_accuracy", 0.0) for n in names]
        roc_aucs = [self.results[n].get("mean_roc_auc", 0.0) for n in names]

        # Bar Chart: Balanced Accuracy & ROC-AUC across Architectures
        x = np.arange(len(short_names))
        width = 0.35

        fig, ax = plt.subplots(figsize=(11, 6), dpi=160)
        rects1 = ax.bar(x - width/2, bal_accs, width, yerr=bal_stds, label="Balanced Accuracy", color="#2b5c8f", capsize=4, edgecolor="black", linewidth=0.8)
        rects2 = ax.bar(x + width/2, roc_aucs, width, label="ROC-AUC", color="#d95f02", alpha=0.9, edgecolor="black", linewidth=0.8)

        ax.set_ylabel("Score", fontsize=12, fontweight="bold")
        title = "Behavior recognition across model configurations" if self.behavior_labels else "Screening Performance: Unimodal vs. Multimodal Architectures"
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, fontsize=10, fontweight="bold")
        ax.legend(loc="lower right", fontsize=11)
        ax.set_ylim(0.0 if self.behavior_labels else 0.4, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.6)

        for rect in rects1:
            h = rect.get_height()
            ax.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

        plt.tight_layout()
        plot_path = self.figures_dir / "modality_comparison_bar.png"
        plt.savefig(plot_path)
        plt.close()
        logger.info(f"Saved comparative bar chart to {plot_path}")


# ==============================================================================
# CLI Entry Point
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Empirical Benchmark for Multimodal Autism Screening")
    parser.add_argument("--folds", type=int, default=5, help="Number of cross-validation folds")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs per fold")
    parser.add_argument("--batch_size", type=int, default=16, help="Training batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--smoke_test", action="store_true", help="Quick smoke test with 2 folds and 2 epochs")

    args = parser.parse_args()
    dataset = MultimodalAutismDataset()

    evaluator = ModelBenchmarkEvaluator(
        dataset=dataset,
        n_folds=2 if args.smoke_test else args.folds,
        num_epochs=2 if args.smoke_test else args.epochs,
        batch_size=args.batch_size,
        random_seed=args.seed,
    )
    evaluator.run_benchmark()
