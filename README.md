# Multimodal Recognition of Annotated Autism-Related Behaviors

This project compares facial landmarks, acoustic MFCCs, and reviewed child-speech embeddings for recognizing annotated autism-related behaviors in AV-ASD clips. The revised benchmark predicts clip-level behavior annotations. Background clips carry no target annotation. The benchmark groups clips by source recording at both levels of nested cross-validation and compares fixed baselines with budget-matched genetic and random searches.

## Current manuscript and benchmark

- **Working manuscript** — `paper/Final_Journal.tex`, `paper/Final_Journal_Revision_Draft.pdf`, and `paper/figures/`.
- **Local reviewer materials** — `paper/REVIEWER_RESPONSE_DRAFT.md` and `runs/kaggle/AVASD_IEEE_Review_Supplement.zip`. The ZIP includes the exact landmark indices, training records, and coded folds and predictions. Access to clip-level outputs follows the institutional determination and applicable data-use terms.
- **Coded cohort table** — 171 clip aliases, their source-recording aliases, and the binary behavior annotations. These aliases match the reviewer supplement. Media acquisition and feature extraction use a separate local manifest with the source identifiers. [Coded cohort CSV](paper/av_asd_cohort_coded.csv)
- **Completed run** — `runs/kaggle/final-results/benchmark/` and `runs/kaggle/final-explanations/`. The evaluation guide records the run, input requirements, speech review, and Overleaf steps. [Revised evaluation](paper/REVISED_EVALUATION.md)
- **Original submission and interim results** — the local sibling folder `early_autism_screening_archive_2026-12-14` preserves original paths and includes a checksum manifest. `paper/submitted_benchmark.csv` remains an input for the historical comparison export.

## Quick start

Use CPython 3.11 for a local reproduction environment. Create and activate a virtual environment, then install from the repository root.

```powershell
python -m pip install -r requirements-paper.txt
python -m pip install --no-deps -e .
python -m unittest discover -s tests -p test_paper_protocol.py
python -m src.evaluation.paper_protocol --smoke-test --output runs/revision-smoke
```

The smoke test uses synthetic data to exercise all nine model variants. Use a fresh output directory for each new run. The full benchmark uses locally acquired recordings, reviewed child-speech intervals, and pinned feature-extraction models. [Evaluation commands](paper/REVISED_EVALUATION.md#commands) · [AV-ASD acquisition instructions](https://github.com/ShijianDeng/AV-ASD)

See [`CITATION.cff`](CITATION.cff) for repository citation details.
