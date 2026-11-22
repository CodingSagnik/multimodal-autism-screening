"""
src/explainability/lime_explainer.py

LIME (Local Interpretable Model-agnostic Explanations) Module for Multimodal Autism Late Fusion (Phase 3).
Provides:
- Tabular LIME explanations over the 320D multimodal fused latent space.
- Modality-level attribution breakdown for local decisions.
- Direct side-by-side contrastive explanations between ASD and Control clinical profiles.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import lime
import lime.lime_tabular
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data_processing.multimodal_dataset import MultimodalAutismDataset
from src.models.fusion_model import MultimodalAutismClassifier


class MultimodalLIMEExplainer:
    """
    Computes local linear surrogate explanations (LIME) on the multimodal
    fused feature space of MultimodalAutismClassifier.
    """

    def __init__(
        self,
        model: MultimodalAutismClassifier,
        dataset: MultimodalAutismDataset,
        modality_weights: Optional[Sequence[float]] = None,
        n_background_samples: int = 50,
        random_seed: int = 42,
        device: str = "auto",
        background_indices: Optional[Sequence[int]] = None,
        class_names: Optional[Sequence[str]] = None,
    ):
        self.model = model
        self.dataset = dataset
        self.modality_weights = tuple(modality_weights) if modality_weights is not None else None
        self.n_background_samples = min(n_background_samples, len(dataset))
        self.random_seed = random_seed
        self.class_names = list(class_names) if class_names is not None else ["Control", "ASD"]

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model.to(self.device)
        self.model.eval()

        self.use_text = model.use_text
        self.v_dim = model.vision_dim
        self.a_dim = model.audio_dim
        self.t_dim = model.text_dim
        self.fused_dim = model.fused_dim

        # Feature names
        self.feature_names = (
            [f"vision_{i:03d}" for i in range(self.v_dim)]
            + [f"audio_{i:03d}" for i in range(self.a_dim)]
            + ([f"text_{i:02d}" for i in range(self.t_dim)] if self.use_text else [])
        )

        # Background feature matrix for LIME distribution modeling
        if background_indices is None:
            background_indices = list(range(self.n_background_samples))
        self.background_features, _ = self._extract_latent_features(background_indices)

        self.explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=self.background_features,
            feature_names=self.feature_names,
            class_names=self.class_names,
            mode="classification",
            random_state=self.random_seed,
            discretize_continuous=True,
        )

    def _extract_latent_features(
        self, indices: Optional[Sequence[int]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        sample_indices = (
            list(indices) if indices is not None else list(range(len(self.dataset)))
        )
        loader = DataLoader(
            torch.utils.data.Subset(self.dataset, sample_indices),
            batch_size=16,
            shuffle=False,
        )

        all_fused: List[np.ndarray] = []
        all_labels: List[int] = []

        with torch.no_grad():
            for batch in loader:
                video = batch["video"].to(self.device)
                audio = batch["audio"].to(self.device)
                text = batch.get("text", None)
                if text is not None:
                    text = text.to(self.device)
                video_mask = batch.get("video_mask", None)
                if video_mask is not None:
                    video_mask = video_mask.to(self.device)
                labels = batch["label"]

                _, sub = self.model(
                    video,
                    audio,
                    text,
                    video_mask=video_mask,
                    modality_weights=self.modality_weights,
                    return_sub_features=True,
                )
                fused = sub["fused"].cpu().numpy()
                all_fused.append(fused)
                all_labels.extend(labels.numpy().astype(int).tolist())

        return np.vstack(all_fused), np.array(all_labels)

    def _predict_proba_from_fused(self, fused_np: np.ndarray) -> np.ndarray:
        """
        Predicts 2-class probability distribution [P(Control), P(ASD)] for LIME.
        """
        self.model.eval()
        fused_tensor = torch.from_numpy(fused_np).float().to(self.device)
        with torch.no_grad():
            logits = self.model.fusion_head(fused_tensor)
            p_asd = torch.sigmoid(logits.squeeze(1)).cpu().numpy()

        if p_asd.ndim == 0:
            p_asd = np.array([p_asd])
        p_ctrl = 1.0 - p_asd
        return np.column_stack([p_ctrl, p_asd])

    def explain_sample(
        self, sample_idx: int, num_features: int = 15
    ) -> Dict[str, Any]:
        """
        Computes LIME explanation for a single pediatric sample.
        """
        fused_vec, labels = self._extract_latent_features([sample_idx])
        vec = fused_vec[0]
        true_label = labels[0]
        sample_id = self.dataset.active_ids[sample_idx]

        probs = self._predict_proba_from_fused(fused_vec)[0]

        exp = self.explainer.explain_instance(
            data_row=vec,
            predict_fn=self._predict_proba_from_fused,
            num_features=num_features,
            labels=(1,),  # Explain ASD class (1)
        )

        feature_weights = exp.as_list(label=1)

        # Modality contribution sums
        v_contrib = sum(abs(w) for name, w in feature_weights if "vision" in name)
        a_contrib = sum(abs(w) for name, w in feature_weights if "audio" in name)
        t_contrib = sum(abs(w) for name, w in feature_weights if "text" in name)

        return {
            "sample_idx": sample_idx,
            "sample_id": sample_id,
            "true_label": int(true_label),
            "label_name": self.class_names[true_label],
            "prob_control": float(probs[0]),
            "prob_asd": float(probs[1]),
            "feature_weights": feature_weights,
            "modality_contributions": {
                "vision": float(v_contrib),
                "audio": float(a_contrib),
                "text": float(t_contrib),
            },
            "lime_explanation_obj": exp,
        }

    def explain_batch(
        self, sample_indices: Sequence[int], num_features: int = 15
    ) -> List[Dict[str, Any]]:
        """
        Generates LIME explanations across a batch of sample indices.
        """
        return [self.explain_sample(idx, num_features=num_features) for idx in sample_indices]

    # =========================================================================
    # Visualizations
    # =========================================================================

    def plot_sample_explanation(
        self, explanation: Dict[str, Any], save_path: Union[str, Path]
    ) -> None:
        """
        Plots horizontal bar chart of local LIME decision rules.
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        features = [f[0] for f in explanation["feature_weights"]][::-1]
        weights = [f[1] for f in explanation["feature_weights"]][::-1]
        colors = ["#d73027" if w > 0 else "#4575b4" for w in weights]

        plt.figure(figsize=(10, 6), dpi=150)
        plt.barh(features, weights, color=colors, edgecolor="black", linewidth=0.8)
        plt.axvline(0, color="black", linewidth=1.0)
        plt.title(
            f"LIME Explanation: {explanation['sample_id']} "
            f"(Label: {explanation['label_name']} | P(positive)={explanation['prob_asd']:.3f})",
            fontsize=12,
            fontweight="bold",
        )
        plt.xlabel("LIME feature weight for the positive class", fontsize=10)
        plt.grid(axis="x", linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

    def compare_asd_vs_control(
        self, asd_idx: int, control_idx: int, save_path: Union[str, Path]
    ) -> None:
        """
        Produces a side-by-side comparative diagnostic explanation between
        an ASD patient and a Control patient.
        """
        exp_asd = self.explain_sample(asd_idx, num_features=10)
        exp_ctrl = self.explain_sample(control_idx, num_features=10)
        self.plot_comparison((exp_asd, exp_ctrl), save_path)

    @staticmethod
    def plot_comparison(explanations, save_path: Union[str, Path]) -> None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
        for ax, explanation in zip((ax1, ax2), explanations):
            features, weights = zip(*reversed(explanation["feature_weights"]))
            colors = ["#d73027" if weight > 0 else "#4575b4" for weight in weights]
            ax.barh(features, weights, color=colors, edgecolor="black", linewidth=0.8)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_title(
                f"{explanation['label_name']} | {explanation['sample_id']}\n"
                f"P(positive) = {explanation['prob_asd']:.3f}",
                fontweight="bold", fontsize=11,
            )
            ax.set_xlabel("Feature weight", fontsize=10)
            ax.grid(axis="x", linestyle="--", alpha=0.5)
        fig.suptitle("Multimodal LIME case comparison", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(save_path)
        plt.close(fig)
