from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data_processing.paper_features import ANNOTATIONS, COHORT, PaperFeatureDataset, sha256
from src.evaluation.paper_protocol import GA_MODEL, FoldDataset, build_model, set_seed, write_json
from src.explainability.lime_explainer import MultimodalLIMEExplainer
from src.explainability.shap_explainer import MultimodalSHAPExplainer
from src.optimization.ga_chromosome import GAChromosome


MODALITY_RANGES = {"vision": slice(0, 128), "audio": slice(128, 256), "text": slice(256, 320)}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def choose_background(train, dataset, limit, seed):
    rng = np.random.default_rng(seed)
    positive = [i for i in train if dataset.labels_map[dataset.active_ids[i]] == 1]
    negative = [i for i in train if dataset.labels_map[dataset.active_ids[i]] == 0]
    n_pos = min(len(positive), limit - 1, max(1, round(limit * len(positive) / len(train))))
    n_neg = min(len(negative), limit - n_pos)
    n_pos = min(len(positive), limit - n_neg)
    return rng.choice(positive, n_pos, replace=False).tolist() + rng.choice(negative, n_neg, replace=False).tolist()


def choose_cases(predictions):
    cases = {}
    for label in (0, 1):
        correct = [clip for clip, (_, y, p) in predictions.items() if y == label == int(p >= 0.5)]
        if correct:
            clip = min(correct, key=lambda clip: (abs(predictions[clip][2] - label), clip))
            cases[clip] = ("Background example", "Annotated behavior example")[label]
    errors = [clip for clip, (_, y, p) in predictions.items() if y != int(p >= 0.5)]
    if errors:
        clip = min(errors, key=lambda clip: (-abs(predictions[clip][2] - predictions[clip][1]), clip))
        cases[clip] = "Misclassified example"
    return cases


def plot_temporal_attention(model, sample, device, path):
    video = sample["video"].unsqueeze(0).to(device)
    mask = sample["video_mask"].unsqueeze(0).to(device)
    with torch.no_grad():
        _, weights = model.vision_model(video, return_features=True, return_attention_weights=True, mask=mask)
    times = np.arange(video.shape[1]) / 5
    valid = mask.flatten().cpu().numpy()
    attention = weights.flatten().cpu().numpy()
    fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
    ax.bar(times[valid], attention[valid], width=0.16, label="Valid detection")
    if (~valid).any():
        ax.scatter(times[~valid], np.zeros((~valid).sum()), color="0.45", marker="x", label="Missing or padded")
    ax.set(xlabel="Time (s)", ylabel="Temporal pooling weight")
    ax.legend(loc="best")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def explain(dataset, run, output, samples, background_size, device):
    metadata = read_json(run / "run.json")
    split = read_json(run / "splits.json")
    if metadata["status"] != "complete" or metadata["result_kind"] != "avasd_behavior_resubmission":
        raise ValueError("Select a completed revised AV-ASD run.")
    if split["ordered_clip_ids"] != dataset.active_ids or metadata["data_provenance"] != dataset.provenance:
        raise ValueError("The requested features do not match the training run.")
    with (run / "predictions.csv").open(newline="", encoding="utf-8") as file:
        predictions = {
            row["clip_id"]: (int(row["fold"]), int(row["label"]), float(row["probability"]))
            for row in csv.DictReader(file) if row["model"] == GA_MODEL
        }
    if set(predictions) != set(dataset.active_ids):
        raise ValueError("The GA model must have an out-of-fold prediction for every clip.")
    cases = choose_cases(predictions)
    if samples < 1 or background_size < 2:
        raise ValueError("Use a positive SHAP budget and at least two background samples.")
    output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed = metadata["experiment"]["seed"]
    shap_arrays, attribution_rows, case_records, fold_records = [], [], [], []
    local_explanations = {}
    for fold in split["folds"]:
        fold_number = fold["fold"]
        fold_path = run / f"fold_{fold_number:02d}"
        train, test = fold["train"], fold["test"]
        weights = fold_path / "ga.pt"
        config = read_json(fold_path / "ga.json")
        if config["checkpoint_sha256"] != sha256(weights):
            raise ValueError(f"Checkpoint checksum mismatch for fold {fold_number}.")
        training_groups = {dataset.groups[i] for i in train}
        if any(dataset.groups[i] in training_groups for i in test):
            raise ValueError("An explanation clip shares a source with its training data.")
        if set(train) & set(test) or any(predictions[dataset.active_ids[i]][0] != fold_number for i in test):
            raise ValueError(f"Inconsistent split or predictions at fold {fold_number}.")
        set_seed(seed + fold_number)
        fold_data = FoldDataset(dataset, statistics=read_json(fold_path / "audio_normalization.json"))
        chromosome = GAChromosome.from_dict(config["chromosome"])
        model = build_model("trimodal", chromosome)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        background = choose_background(train, dataset, min(background_size, len(train)), seed + fold_number)
        kwargs = {
            "modality_weights": chromosome.get_modality_weights(), "random_seed": seed + fold_number,
            "background_indices": background, "device": device,
        }
        explainer = MultimodalSHAPExplainer(model, fold_data, **kwargs)
        results = explainer.compute_shap_values(indices=test, n_samples=samples)
        observed = np.array([predictions[clip][2] for clip in results["sample_ids"]])
        if not np.allclose(observed, results["predictions"], atol=1e-5, rtol=1e-5):
            raise ValueError(f"Replayed probabilities do not match for fold {fold_number}.")
        shap_arrays.append(results["shap_values"])
        for j, clip in enumerate(results["sample_ids"]):
            i = results["explained_indices"][j]
            probability = float(results["predictions"][j])
            attribution_rows.append({
                "sample_id": clip, "sample_idx": i, "fold": fold_number,
                "label": int(results["labels"][j]), "probability": probability,
                "absolute_modality_attribution": {name: float(group[j]) for name, group in results["modality_shap"].items()},
                "shap_additivity_residual": probability - results["base_value"] - float(results["shap_values"][j].sum()),
                "video_has_detection": bool(fold_data[i]["video_mask"].any()),
                "text_available": bool(fold_data[i]["text"].any()),
            })
        fold_records.append({
            "fold": fold_number, "background_clip_ids": [dataset.active_ids[i] for i in background],
            "checkpoint_sha256": sha256(weights), "base_value": results["base_value"],
        })
        explainer.plot_shap_summary(results, output / f"top_latent_features_fold_{fold_number:02d}.png")
        fold_cases = [i for i in test if dataset.active_ids[i] in cases]
        if fold_cases:
            lime = MultimodalLIMEExplainer(model, fold_data, **kwargs, class_names=["Background", "Annotated behavior"])
            for i in fold_cases:
                name = cases[dataset.active_ids[i]]
                prefix = output / name.lower().replace(" ", "_")
                explanation = lime.explain_sample(i, num_features=10)
                explanation["sample_id"] = name
                local_explanations[name] = explanation
                lime.plot_sample_explanation(explanation, prefix.with_name(prefix.name + "_lime.png"))
                record = next(row for row in attribution_rows if row["sample_idx"] == i)
                case_records.append({
                    **record, "example": name, "lime_rules": explanation["feature_weights"],
                    "lime_surrogate_r2": float(explanation["lime_explanation_obj"].score),
                })
                raw_audio = dataset[i]["audio"].numpy()
                fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
                chart = ax.imshow(raw_audio, extent=(0, 10, -0.5, 39.5), aspect="auto", origin="lower")
                ax.set(xlabel="Time across the padded 10 s window", ylabel="MFCC coefficient")
                fig.colorbar(chart, label="MFCC value")
                fig.savefig(prefix.with_name(prefix.name + "_mfcc.png"), dpi=180)
                plt.close(fig)
                plot_temporal_attention(model, fold_data[i], explainer.device,
                                        prefix.with_name(prefix.name + "_attention.png"))
    if len(attribution_rows) != len(dataset) or {r["sample_id"] for r in attribution_rows} != set(dataset.active_ids):
        raise RuntimeError("The explanations must cover every clip once.")
    values = np.vstack(shap_arrays)
    np.savez_compressed(output / "shap_values.npz", values=values,
                        clip_ids=[row["sample_id"] for row in attribution_rows])
    importance = {name: float(np.abs(values[:, region]).sum(axis=1).mean())
                  for name, region in MODALITY_RANGES.items()}
    explainer.plot_modality_importance({"mean_abs_modality": importance,
                                       "modality_labels": ["Vision", "Audio", "Speech text"]},
                                      output / "modality_importance.png")
    correct_examples = ("Annotated behavior example", "Background example")
    if set(correct_examples) <= local_explanations.keys():
        MultimodalLIMEExplainer.plot_comparison(
            [local_explanations[name] for name in correct_examples], output / "lime_contrastive_cases.png"
        )
    write_json(output / "explanations.json", {
        "source_run_id": metadata.get("run_id"),
        "shap_budget": samples, "folds": fold_records, "mean_absolute_modality_attribution": importance,
        "modality_latent_ranges": {name: [region.start, region.stop] for name, region in MODALITY_RANGES.items()},
        "example_selection": "closest-to-correct probability in each correctly classified class and highest-confidence error, when available",
        "cases": case_records, "clips": attribution_rows,
    })


def main():
    parser = argparse.ArgumentParser(description="Explain a completed IEEE Access reconstruction run.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, default=COHORT)
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--background", type=int, default=30)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    dataset = PaperFeatureDataset(args.features, args.cohort, args.annotations)
    explain(dataset, args.run, args.output, args.samples, args.background, args.device)


if __name__ == "__main__":
    main()
