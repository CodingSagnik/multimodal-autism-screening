"""Draw vector figures for the source-grouped AV-ASD manuscript."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


INK = "#182b42"
LINE = "#56677d"
BLUE = "#235c8a"
ORANGE = "#ad541c"
GREEN = "#207663"
PURPLE = "#6a518e"
NEUTRAL_FILL = "#eef2f7"


def canvas(height, bounds):
    fig = plt.figure(figsize=(7, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, bounds[0]), ylim=(0, bounds[1]))
    ax.set_axis_off()
    return fig, ax


def box(ax, x, y, width, height, label, *, color=INK, fill=NEUTRAL_FILL, font=9.5, bold=False):
    patch = FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor=fill, edgecolor=color, linewidth=0.9,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, label, color=color, ha="center", va="center",
            fontsize=font, fontweight="semibold" if bold else "normal", linespacing=1.25)


def arrow(ax, start, end, *, color=LINE):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=10, color=color,
        linewidth=0.95, shrinkA=0.7, shrinkB=1.2,
    ))


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)


def architecture(path):
    fig, ax = canvas(3.65, (14, 8.4))
    lanes = [
        (0.22, BLUE, "#eaf3fa", "Vision",
         "Video at 5 Hz\n92 normalized 3D landmarks",
         "Temporal conv. + group norm\nTwo-layer BiLSTM\nMasked temporal pooling",
         r"$w_v\mathbf{h}_v$   ·   128 features"),
        (4.92, ORANGE, "#fbefe7", "Audio",
         "16 kHz mono waveform\n40 MFCCs × 313 time bins",
         "Three 2-D CNN blocks\nGlobal average pooling\nLinear projection + layer norm",
         r"$w_a\mathbf{h}_a$   ·   128 features"),
        (9.62, GREEN, "#e9f5f1", "Speech text",
         "Reviewed English child speech\nWhisper → filter → DistilBERT",
         "768 → 256 → 128 → 64 MLP\nZero representation if speech\nis unavailable",
         r"$w_t\mathbf{h}_t$   ·   64 features"),
    ]
    for x, color, fill, heading, inputs, encoder, vector in lanes:
        center = x + 2.08
        ax.text(center, 8.05, heading, ha="center", va="center", color=color,
                fontsize=11.5, fontweight="bold")
        box(ax, x, 6.35, 4.16, 1.27, inputs, color=color, fill=fill)
        box(ax, x, 3.94, 4.16, 1.80, encoder, color=color, fill=fill)
        box(ax, x, 2.61, 4.16, 0.77, vector, color=color, fill=fill)
        for start, end in ((6.35, 5.74), (3.94, 3.38), (2.61, 2.08)):
            arrow(ax, (center, start), (center, end), color=color)

    box(ax, 0.22, 1.36, 13.56, 0.72, "Concatenate the scaled vectors   ·   320 fusion features", bold=True)
    arrow(ax, (7, 1.36), (7, 0.99))
    box(ax, 0.85, 0.12, 12.3, 0.87,
        "Two linear blocks with layer norm, ReLU and dropout → logit → positive-label probability")
    save(fig, path)


def nested_evaluation(path):
    fig, ax = canvas(2.37, (14, 4.75))
    box(ax, 0.24, 3.66, 13.52, 0.84,
        "171 clips from 133 source recordings   ·   Five source-grouped outer folds", bold=True)
    arrow(ax, (5.2, 3.66), (5.2, 3.10))
    arrow(ax, (12, 3.66), (12, 3.10), color=ORANGE)
    box(ax, 0.24, 2.26, 9.92, 0.84, "Outer training partition   ·   Four outer folds")
    box(ax, 10.72, 2.26, 3.04, 0.84, "Outer test partition\nOne held-out fold",
        color=ORANGE, fill="#fbefe7", font=9)
    arrow(ax, (1.89, 2.26), (1.89, 1.68))
    arrow(ax, (12.24, 2.26), (12.24, 1.68), color=ORANGE)
    box(ax, 0.24, 0.61, 3.30, 1.07, "Fit and score candidates\n3 grouped inner splits",
        color=BLUE, fill="#eaf3fa", font=9)
    box(ax, 4.03, 0.61, 2.85, 1.07, "Select candidate\nBy mean inner score",
        color=BLUE, fill="#eaf3fa", font=9)
    box(ax, 7.37, 0.61, 2.79, 1.07, "Refit from scratch\nAll outer training clips", font=9)
    box(ax, 10.72, 0.61, 3.04, 1.07, "Score held-out clips\nand store probabilities",
        color=ORANGE, fill="#fbefe7")
    for left, right in ((3.54, 4.03), (6.88, 7.37), (10.16, 10.72)):
        arrow(ax, (left, 1.145), (right, 1.145))
    ax.text(7, 0.26, "Repeat with each outer fold held out once", ha="center", va="center",
            fontsize=9.5, color=LINE)
    save(fig, path)


def search_progress(run, path):
    histories = [
        json.loads(trial.read_text(encoding="utf-8"))
        for trial in sorted(run.glob("fold_*/search_trials.json"))
    ]
    series = [
        ("ga", "Joint GA", BLUE, "-"),
        ("random_joint", "Joint random search", ORANGE, "--"),
        ("ga_hyperparameters", "Hyperparameters-only GA", GREEN, "-."),
        ("ga_weights", "Weights-only GA", PURPLE, ":"),
    ]
    fig, ax = plt.subplots(figsize=(3.45, 2.95), layout="constrained")
    for key, label, color, linestyle in series:
        scores = np.array([[entry["fitness"] for entry in fold[key]] for fold in histories])
        best = np.maximum.accumulate(scores, axis=1)
        ax.step(np.arange(20, best.shape[1] + 1), 100 * best[:, 19:].mean(axis=0), where="post",
                label=label, color=color, linestyle=linestyle, linewidth=1.75)
    ax.set(xlabel="Candidates scored per outer fold", ylabel="Mean best inner\nbalanced accuracy (%)",
           xlim=(20, 200), xticks=[20, 60, 100, 140, 200])
    ax.grid(axis="y", color="#dfe5ed")
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="outside lower center", ncols=2, fontsize=8.2, frameon=False,
               columnspacing=0.9, handlelength=2.0, handletextpad=0.5, borderpad=0.2)
    save(fig, path)


def paired_effects(rows, names, path):
    fig, ax = plt.subplots(figsize=(7, 3.05), layout="constrained")
    for index, row in enumerate(rows):
        value = 100 * row["balanced_accuracy_difference"]
        low, high = (100 * bound for bound in row["balanced_accuracy_difference_ci95"])
        color = BLUE if names[row["target"]] == "Joint GA" else GREEN
        ax.errorbar(value, index, xerr=[[value - low], [high - value]], fmt="o",
                    color=color, markersize=5.0, linewidth=1.5, capsize=2.5)
    labels = [f'{names[row["target"]]} vs. {names[row["comparator"]]}' for row in rows]
    ax.set_yticks(np.arange(len(rows)), labels=labels, fontsize=9.3)
    ax.invert_yaxis()
    ax.axvline(0, color=LINE, linestyle="--", linewidth=1)
    ax.set(xlabel="Paired balanced-accuracy difference (percentage points)", xlim=(-8, 30))
    ax.grid(axis="y", color="#e4e9ef")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    save(fig, path)
