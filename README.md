# Multimodal Early Autism Screening

**Distinguishing Pandemic-Induced Environmental Delays via Evolutionary Late Fusion and Explainable Artificial Intelligence**

Sagnik Ray, Ishita Manna, Indrani Hazra, Snehal Tripathy, A. Rajya Lakshmi, and Beebi Naseeba. Manuscript submitted to IEEE Access.

This research project uses facial landmarks, acoustic MFCCs, and speech embeddings to predict annotated behavior in AV-ASD clips. The model combines the three streams through late fusion. A genetic algorithm tunes modality weights, optimizer settings, dropout, and classifier widths. KernelSHAP and LIME explain the model's predictions. The environmental attribution grouping and its 0.35 cutoff are exploratory.

## Results and provenance

The [submitted benchmark](paper/submitted_benchmark.csv) transcribes Table 3 and is the primary results reference. The manuscript reports **80.55%** balanced accuracy for GA-optimized trimodal fusion, **72.6%** for equal-weight trimodal fusion, and **84.0%** for the audio-only model.

The [results provenance](paper/RESULTS_PROVENANCE.md) links the **80.55%** value to its saved evaluation summary, GA log, final population, and model checksum. The saved population has **10 candidates**. The manuscript describes **20**. The **84.11%** value in the [historical benchmark](paper/tables/model_comparison.md) comes from a separate recorded evaluation. The submission PDF and draft sources are kept locally.

[`paper/REPRODUCIBILITY.md`](paper/REPRODUCIBILITY.md) documents the runnable protocol reconstruction, the inputs required, and how to trace newly generated results. The 171 local clip IDs and binary labels are in [`paper/av_asd_cohort.csv`](paper/av_asd_cohort.csv). The labels indicate whether behaviors were annotated in each clip. The standalone questionnaire and EEG material play no role in this experiment.

## Quick start

Use CPython 3.11 for the reconstruction environment. Create and activate a virtual environment, then install from the repository root.

```powershell
python -m pip install -r requirements-paper.txt
python -m pip install --no-deps -e .
python -m src.evaluation.paper_protocol --smoke-test --output runs/smoke
python -m unittest discover -s tests -p test_paper_protocol.py
```

The smoke test trains and evaluates all six model configurations on synthetic data, including a two-fold nested GA exercise. Use a fresh output path for each run. Each `run.json` records its run ID and whether the inputs were synthetic. The full AV-ASD reconstruction additionally requires the original or newly reviewed child-speech intervals, the landmark index list, raw media, and fixed model revisions. See the [reproduction instructions](paper/REPRODUCIBILITY.md).

## Repository layout

- `src/data_processing/paper_features.py` prepares and validates the three inputs.
- `src/evaluation/paper_protocol.py` runs source-grouped nested validation and exports fold models, predictions, statistics, and plots.
- `src/evaluation/paper_xai.py` explains out-of-fold predictions from saved checkpoints.
- `paper/` stores the reference cohort, submitted benchmark transcription, and historical publication assets.
- `data/` and `models/` are local storage for source material, intermediate features, and legacy weights. See the [original AV-ASD dataset](https://github.com/ShijianDeng/AV-ASD) for acquisition and usage information.

See [`CITATION.cff`](CITATION.cff) for repository citation details.
