"""Stage aggregate IEEE Access tables and figures from a completed grouped run."""

import argparse
import json
import shutil
from pathlib import Path

from paper.revision_figures import architecture, nested_evaluation, paired_effects, search_progress


MODEL_NAMES = {
    "Unimodal Vision (3D Landmarks)": "Vision",
    "Unimodal Audio (Acoustic CNN)": "Audio CNN",
    "Unimodal Text (Whisper ASR)": "Speech text",
    "Bimodal Late Fusion (Vision + Audio)": "Vision + audio",
    "Trimodal Late Fusion (Equal Weights)": "Equal weights",
    "Trimodal Late Fusion (GA Weights Only)": "Weights-only GA",
    "Trimodal Late Fusion (GA Hyperparameters Only)": "Hyperparameters-only GA",
    "Trimodal Late Fusion (GA-Optimized)": "Joint GA",
    "Trimodal Late Fusion (Joint Random Search)": "Joint random search",
}
METRICS = ("balanced_accuracy", "macro_f1", "roc_auc", "pr_auc", "sensitivity", "specificity")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(caption, label, alignment, headings, rows):
    body = [" & ".join(row) + r" \\" for row in [headings, *rows]]
    body.insert(1, r"\midrule")
    return "\n".join([
        r"\begin{table*}[!t]", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        r"\centering\small", r"\begin{tabular}{@{}" + alignment + r"@{}}",
        r"\toprule", *body, r"\bottomrule", r"\end{tabular}", r"\end{table*}",
    ])


def figure(filename, caption, label, *, wide=False, width=r"\linewidth"):
    environment = "figure*" if wide else "figure"
    return "\n".join([
        rf"\begin{{{environment}}}[!t]", r"\centering",
        rf"\includegraphics[width={width}]{{{filename}}}",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}", rf"\end{{{environment}}}",
    ])


def stage(run, explanations, output):
    metadata = read_json(run / "run.json")
    attribution = read_json(explanations / "explanations.json")
    if metadata["status"] != "complete" or metadata["result_kind"] != "avasd_behavior_resubmission":
        raise ValueError("Select a completed AV-ASD revision run.")
    if attribution["source_run_id"] != metadata["run_id"] or len(attribution["clips"]) != 171:
        raise ValueError("The explanation outputs must cover the completed benchmark.")
    metrics = read_json(run / "metrics.json")
    if metrics.keys() != MODEL_NAMES.keys():
        raise ValueError("The benchmark must report all nine comparison arms.")
    pairs = [
        row
        for name in ("paired_comparisons", "fixed_paired_comparisons", "search_ablation_comparisons")
        for row in read_json(run / f"{name}.json")["comparisons"]
    ]
    settings = []
    for fold in range(1, 6):
        chromosome = read_json(run / f"fold_{fold:02d}" / "ga.json")["chromosome"]
        inner = chromosome["metadata"]["inner_balanced_accuracy"]
        genes = ("w_vision", "w_audio", "w_text", "dropout1", "dropout2")
        settings.append([
            str(fold), *(f"{chromosome[k]:.4f}" for k in genes),
            f"{chromosome['learning_rate']:.3g}", f"{chromosome['weight_decay']:.3g}",
            f"{chromosome['fusion_hidden1']}, {chromosome['fusion_hidden2']}",
            ", ".join(f"{score:.3f}" for score in inner), f"{chromosome['fitness']:.3f}",
        ])

    def paired_cell(row, name, scale, digits):
        value = row[name] * scale
        low, high = (v * scale for v in row[f"{name}_ci95"])
        return rf"\({value:+.{digits}f}\;[{low:.{digits}f},\,{high:.{digits}f}]\)"

    summaries = [[label, *(
        rf"\({100 * metrics[name][f'mean_{key}']:.2f} \pm {100 * metrics[name][f'std_{key}']:.2f}\)"
        for key in METRICS
    )] for name, label in MODEL_NAMES.items()]
    paired_rows = [[
        MODEL_NAMES[row["target"]], MODEL_NAMES[row["comparator"]],
        paired_cell(row, "balanced_accuracy_difference", 100, 2),
        paired_cell(row, "brier_difference", 1, 4),
    ] for row in pairs]
    sections = [
        table("Source-Grouped Outer-Fold Mean and Standard Deviation in Percentage Units",
              "tab:grouped_results", "lrrrrrr", ["Model", "Balanced accuracy", "Macro F1", "ROC area",
                                               "PR area", "Sensitivity", "Specificity"], summaries),
        table("Paired Differences With 95 Percent Source-Recording Bootstrap Intervals",
              "tab:paired_results", "llrr", ["Model", "Comparator", "Balanced accuracy (points)", "Brier score"],
              paired_rows),
        table("Joint GA Configurations Selected on the Inner Folds",
              "tab:search_winners", "crrrrrrrrcc",
              ["Fold", r"\(w_v\)", r"\(w_a\)", r"\(w_t\)", r"\(d_1\)", r"\(d_2\)", "Learning rate", "Decay", "Widths",
               "Inner scores", "Mean fitness"], settings),
        figure("search_progress.pdf", "Best candidate fitness seen at each budget, averaged over the five searches "
               "for each arm. Fitness is mean balanced accuracy on the three inner validation splits.",
               "fig:search_progress"),
        figure("paired_effects.pdf", "Differences in pooled held-out balanced accuracy for the comparisons in "
               r"Table~\ref{tab:paired_results}. Bars show 95\% source-recording bootstrap intervals. "
               "Positive differences favor the first model.", "fig:paired_effects", wide=True),
        figure("reliability.png", "Held-out reliability and pooled Brier scores. Labels give clip counts in the five equal-width bins. "
               "Vertical intervals resample source recordings. The dashed line indicates perfect calibration.",
               "fig:grouped_calibration", wide=True, width=r"0.83\linewidth"),
        figure("modality_importance.png", "Absolute KernelSHAP attributions summed within each modality block and averaged over the 171 held-out clips.",
               "fig:heldout_importance"),
    ]
    assets = [(run / "reliability.png", "reliability.png"),
              (explanations / "modality_importance.png", "modality_importance.png")]
    if attribution["cases"]:
        case = next((row for row in attribution["cases"] if row["example"] == "Background example"),
                    attribution["cases"][0])
        prefix = case["example"].lower().replace(" ", "_")
        sections.extend([
            figure("example_attention.png", "Temporal pooling weights for the sampled video frames of the illustrated held-out clip.",
                   "fig:example_attention"),
            figure("example_mfcc.png", "MFCC input to the acoustic branch for the same held-out clip. Colors encode coefficient values.",
                   "fig:example_mfcc"),
        ])
        assets.extend([(explanations / f"{prefix}_attention.png", "example_attention.png"),
                       (explanations / f"{prefix}_mfcc.png", "example_mfcc.png")])
    if any(not path.is_file() for path, _ in assets):
        raise FileNotFoundError("The completed run lacks one or more manuscript figures.")
    output.mkdir(parents=True, exist_ok=False)
    for source, name in assets:
        shutil.copyfile(source, output / name)
    architecture(output / "architecture.pdf")
    nested_evaluation(output / "nested_evaluation.pdf")
    search_progress(run, output / "search_progress.pdf")
    paired_effects(pairs, MODEL_NAMES, output / "paired_effects.pdf")
    (output / "revised_results.tex").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--explanations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stage(args.run, args.explanations, args.output)
