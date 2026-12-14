"""Paired analysis of grouped out-of-fold behavior predictions."""

import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def paired_statistics(rows, target, comparators, seed=42, replicates=2000):
    models = defaultdict(dict)
    for row in rows:
        model, clip = row["model"], row["clip_id"]
        if clip in models[model] or not 0 <= row["probability"] <= 1:
            raise ValueError("Expected one valid probability per model and clip.")
        models[model][clip] = row
    ids = sorted(models[target])
    reference = [models[target][clip] for clip in ids]
    labels = np.array([row["label"] for row in reference])
    group_names, groups = np.unique([row.get("evaluation_group", row["source_group"])
                                     for row in reference], return_inverse=True)
    if set(labels) != {0, 1} or len(group_names) < 2:
        raise ValueError("Paired inference requires both classes and multiple independent groups.")
    size = len(group_names)
    rng = np.random.default_rng(seed)
    # Each draw gives all clips from a sampled group the group's multiplicity.
    weights = rng.multinomial(size, np.full(size, 1 / size), size=replicates)
    positive = np.bincount(groups, weights=labels, minlength=size)
    negative = np.bincount(groups, weights=1 - labels, minlength=size)
    valid = ((weights @ positive) > 0) & ((weights @ negative) > 0)
    if not valid.any():
        raise ValueError("No group bootstrap replicate contains both classes.")
    weights = weights[valid]

    def interval(values):
        return np.quantile(values, [0.025, 0.975]).tolist() if len(values) else None

    def grouped_sum(values):
        return np.bincount(groups, weights=values, minlength=size)

    measured = {}
    calibration = {}
    for model in [target, *comparators]:
        if set(models[model]) != set(ids):
            raise ValueError("Models must have predictions for the same clips.")
        records = [models[model][clip] for clip in ids]
        for row, expected in zip(records, reference):
            if any(row.get(key) != expected.get(key) for key in ("fold", "label", "source_group", "evaluation_group")):
                raise ValueError("Paired predictions disagree on fold, class, or group.")
        probabilities = np.array([row["probability"] for row in records])
        predictions = probabilities >= 0.5
        tp = grouped_sum(predictions & (labels == 1))
        tn = grouped_sum(~predictions & (labels == 0))
        ba = (tp.sum() / positive.sum() + tn.sum() / negative.sum()) / 2
        boot_ba = ((weights @ tp) / (weights @ positive) + (weights @ tn) / (weights @ negative)) / 2
        errors = (probabilities - labels) ** 2
        boot_brier = (weights @ grouped_sum(errors)) / (weights @ (positive + negative))
        measured[model] = (float(ba), boot_ba, float(errors.mean()), boot_brier)

        bins = []
        for index in range(5):
            low, high = index / 5, (index + 1) / 5
            member = (probabilities >= low) & ((probabilities < high) if index < 4 else (probabilities <= high))
            count = int(member.sum())
            if not count:
                bins.append({"range": [low, high], "clips": 0, "groups": 0})
                continue
            denominator = weights @ grouped_sum(member)
            usable = denominator > 0
            frequency = (weights @ grouped_sum(member * labels))[usable] / denominator[usable]
            bins.append({"range": [low, high], "clips": count, "groups": len(set(groups[member])),
                         "mean_probability": float(probabilities[member].mean()),
                         "observed_fraction": float(labels[member].mean()),
                         "observed_fraction_ci95": interval(frequency)})
        calibration[model] = {"brier": float(errors.mean()), "brier_ci95": interval(boot_brier),
                              "mean_probability_minus_prevalence": float((probabilities - labels).mean()),
                              "reliability_bins": bins}

    target_ba, target_boot, target_brier, target_brier_boot = measured[target]
    comparisons = []
    for model in comparators:
        ba, boot, brier, brier_boot = measured[model]
        comparisons.append({"target": target, "comparator": model,
                            "target_pooled_balanced_accuracy": target_ba,
                            "comparator_pooled_balanced_accuracy": ba,
                            "balanced_accuracy_difference": target_ba - ba,
                            "balanced_accuracy_difference_ci95": interval(target_boot - boot),
                            "brier_difference": target_brier - brier,
                            "brier_difference_ci95": interval(target_brier_boot - brier_boot)})
    return {"clip_count": len(ids), "group_count": size, "bootstrap_requested": replicates,
            "bootstrap_used": len(weights), "estimand": "pooled clip-weighted out-of-fold predictions",
            "comparisons": comparisons}, calibration


def write_paired_statistics(rows, output, target, comparators, seed):
    paired, calibration = paired_statistics(rows, target, comparators, seed)
    for name, content in (("paired_comparisons", paired), ("calibration", calibration)):
        (output / f"{name}.json").write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    names = ["Joint GA", "Audio CNN", "Equal weights", "Joint random search"]
    figure, axes = plt.subplots(2, 2, figsize=(8, 7), layout="constrained", sharex=True, sharey=True)
    for ax, (model, result), name in zip(axes.flat, calibration.items(), names):
        ax.plot([0, 1], [0, 1], linestyle="--", color="0.65")
        for row in result["reliability_bins"]:
            if row["clips"]:
                x, y = row["mean_probability"], row["observed_fraction"]
                limits = row["observed_fraction_ci95"]
                if limits is not None:
                    ax.vlines(x, *limits, color="#245887", linewidth=1.5)
                ax.scatter(x, y, s=24 + 2 * np.sqrt(row["clips"]), color="#245887")
                ax.annotate(str(row["clips"]), (x, y), xytext=(4, 3), textcoords="offset points", fontsize=8)
        ax.set(title=f"{name} · Brier {result['brier']:.3f}", xlim=(-0.03, 1.03), ylim=(-0.03, 1.03))
    figure.supxlabel("Mean predicted probability in bin")
    figure.supylabel("Observed fraction with annotated behavior")
    figure.savefig(output / "reliability.png", dpi=200)
    plt.close(figure)
