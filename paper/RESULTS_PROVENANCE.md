# Results provenance

[Submitted benchmark](submitted_benchmark.csv) is the primary reference for the IEEE Access article. It transcribes Table 3 at the printed precision. The abstract reports **80.55% ± 4.06 percentage points** balanced accuracy for GA-optimized trimodal fusion.

| Result | Source | What the repository provides |
| --- | --- | --- |
| Submitted benchmark | IEEE Access manuscript, Table 3 | [All six reported models](submitted_benchmark.csv), with the manuscript's rounded metrics. |
| **80.55%**, saved GA evaluation | Local final training checkpoint and saved aggregate evaluation | [Evaluation summary](artifacts/recorded_ga/final_evaluation_metrics.json), [GA evolution log](artifacts/recorded_ga/evolution_log.csv), [final GA population](artifacts/recorded_ga/generation_010.json), and [checkpoint checksum](artifacts/recorded_ga/manifest.json). |
| **84.11%**, historical repository benchmark | Earlier benchmark export with a separate recorded result | [Historical benchmark table](tables/model_comparison.md) and [full-precision export](tables/model_comparison.json). The original invocation and per-fold predictions for this export are unavailable in the workspace. |

## What the saved run establishes

The model checkpoint stores the same aggregate evaluation and selected chromosome as the archived summary. The selected chromosome matches the final GA population file and the final record of search fitness in the evolution log. The **76.08% search fitness** is an optimization metric. The **80.55%** value is the separate five-fold evaluation summary stored in the checkpoint. All six metric means and standard deviations for the GA-optimized model agree with the submitted Table 3 row at the table's printed precision.

The saved generation-10 file contains **10 candidates**. The article describes **20 candidates**. The local workspace, Git history, and archived logs provide no verified record of the 20-candidate run. Verifying the original splits, Brier scores, and Wilcoxon test requires the original fold assignments and out-of-fold probabilities. The original child-speech review and exact landmark index lists are also unavailable. See the [reproduction guide](REPRODUCIBILITY.md) for the remaining evidence and input formats.

## Check the archived evidence

The [manifest](artifacts/recorded_ga/manifest.json) records the original paths and hashes. The archived JSON and CSV files preserve the original values with LF line endings. The training weights remain local at `models/ga_checkpoints/final_model.pt`. The manifest identifies those bytes by SHA-256.

From the repository root, verify the tracked evidence with Python 3.11 or later.

```powershell
python paper/artifacts/recorded_ga/verify.py
```

If you have the local model file, include its path to verify its hash in the same check.

```powershell
python paper/artifacts/recorded_ga/verify.py --checkpoint models/ga_checkpoints/final_model.pt
```

These checks verify the saved files, their agreement, and the rounded GA row. Recomputing empirical metrics requires predictions from a documented run.

## New evaluations

The [reconstruction workflow](REPRODUCIBILITY.md) uses 20 candidates and writes results to a fresh run directory. Its `run.json` identifies the run and its status. When sharing results, include that ID, the recorded preprocessing inputs and fold assignments, `predictions.csv`, `metrics.json`, and `calibration.json`. Report the new run's measured values. The repository has no completed AV-ASD reconstruction with the required reviewed inputs.
