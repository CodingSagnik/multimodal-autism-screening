# Revised AV-ASD evaluation

The working manuscript is `paper/Final_Journal.tex`. Use a completed run whose `result_kind` is `avasd_behavior_resubmission` for manuscript results. Synthetic runs exercise the workflow.

## Completed revision run

The manuscript uses the [verified final Kaggle run](#results-provenance). Its local benchmark directory is `runs/kaggle/final-results/benchmark`. Training ran on an NVIDIA Tesla T4 with Python 3.13.16, PyTorch 2.11.0+cu130, NumPy 2.1.3, and scikit-learn 1.6.1. The feature manifest records extraction with Librosa 0.11.0, MediaPipe 0.10.21, OpenCV 4.11.0.86, and Transformers 4.49.0. Held-out explanations ran locally on an Intel Core i5-1135G7 with Python 3.10.20, PyTorch 2.7.1+cu118, SHAP 0.47.2, and LIME 0.2.0.1.

`runs/kaggle/AVASD_IEEE_Review_Supplement.zip` contains the exact landmark list, training configurations, software versions, all candidate scores, aggregate results, and coded fold assignments and predictions. Its README maps the files to the manuscript. The full run and review inputs contain linkable identifiers and are kept locally under the study's data-use conditions.

To restage the final results from the existing archive and local features, use fresh output paths for commands that regenerate artifacts.

```powershell
python -m src.evaluation.paper_xai --features runs/revised-features --run runs/kaggle/final-results/benchmark --output runs/kaggle/replayed-explanations --device cpu
python -m paper.prepare_revision_results --run runs/kaggle/final-results/benchmark --explanations runs/kaggle/replayed-explanations --output runs/kaggle/restaged-paper-results
```

The manuscript includes the results tables and bibliography directly in `paper/Final_Journal.tex`. For Overleaf, replace the contents of the IEEE Access template's `access.tex` with this file and upload the contents of `paper/figures/` to `figures/` at the project root. Keep the template's class files and graphics in place. Set the main document to `access.tex` and the compiler to pdfLaTeX. The staging command still exports the tables and generates diagrams and plots for reproducibility.

## Inputs

- Use `paper/av_asd_cohort.csv` and the upstream annotations in `data/raw/AV-ASD_repo/dataset/csvs/dataset.csv`. Use the matching MP4 and WAV clip stems in `data/raw/video/` and `data/raw/audio/`. The 171 clips represent 133 source recordings. Verified participant IDs and individual demographics were unavailable. A participant can appear in multiple source recordings.
- The [coded cohort table](av_asd_cohort_coded.csv) uses the same clip and source aliases as the reviewer supplement. Use it to inspect group membership and annotation counts. The feature extraction and Kaggle input commands require the local source-linked manifest described above.
- Use the [completed child-speech review](#child-speech-review) for the revised text features.
- Use [the revised 92 landmark indices](landmarks_revised.json), which retain the legacy anatomical regions with 32 eye, 40 lip, and 20 brow points. They are a documented replacement for the unrecovered historical list. MediaPipe Tasks processes each sampled frame in image mode with one returned face. No target identity is verified or tracked.
- Use the pinned model revisions below, the local Face Landmarker asset, synchronized media, and the institutional determination. Resolve release scope before publishing clip-level artifacts. Local manifests can contain linkable source IDs.

## Child-speech review

The original reviewer exports are `runs/speech_review/primary_review.csv` and `runs/speech_review/independent_review.csv`. The speech audit uses these files and the independent sample in `runs/speech_review/double_review.csv` by default. The final audit is `runs/speech_review/audit-completed/agreement.json` and the adjudicated input is `runs/speech_review/audit-completed/reviewed_speech_intervals.csv`. The primary review found usable speech in 10 of 171 clips. Both reviewers agreed on speech usability for all 35 sampled clips and marked identical boundaries for the sole usable clip in that sample.

The local player is `runs/speech_review/assisted/review.html`. Review up to ten seconds of synchronized media. Save start and end times for intelligible English attributable to the child without adult overlap. Enter one row per eligible interval with `english_child_speech`. For a reviewed clip with zero eligible intervals, leave both times empty and record `no_intelligible_child_speech`, `non_english`, `uncertain_speaker`, or `overlapping_speech`. The independent reviewer should review the sample without access to class labels or the primary decisions. Suggested windows are playback aids. Each reviewer's decisions determine the final intervals.

## Commands

For a new benchmark, use the environment pinned in `requirements-paper.txt`. Run from the repository root with fresh output paths.

```powershell
python -m unittest discover -s tests -p test_paper_protocol.py
python -m src.evaluation.paper_protocol --smoke-test --output runs/revision-smoke

python -m src.data_processing.audit_speech_review --output runs/rebuilt-speech-audit
python -m src.data_processing.paper_features --speech-intervals runs/rebuilt-speech-audit/reviewed_speech_intervals.csv --landmark-indices paper/landmarks_revised.json --whisper-revision 911407f4214e0e1d82085af863093ec0b66f9cd6 --distilbert-revision 12040accade4e8a0f71eabdb258fecc2e7e948be --output runs/rebuilt-features
python -m src.evaluation.paper_protocol --features runs/rebuilt-features --output runs/rebuilt-benchmark
python -m src.evaluation.paper_xai --features runs/rebuilt-features --run runs/rebuilt-benchmark --output runs/rebuilt-explanations --device cpu
python -m paper.prepare_revision_results --run runs/rebuilt-benchmark --explanations runs/rebuilt-explanations --output runs/rebuilt-paper-results
```

Audio uses 1001 centered MFCC time frames averaged into 313 bins after padding the waveform to ten seconds. Training-fold statistics include the resulting padded regions. The vision mask zeros attention on missed detections and padded frames, including all-missing sequences. Text is supplied only for approved English child speech. Empty filtered results use an all-zero text input and a zero latent block. `provenance.json` fingerprints the raw media, reviews, model asset, extractor, inputs, and every feature vector.

## Benchmarks and outputs

Five outer and three inner folds use source-grouped stratification. Per-fold fitting uses 25 fixed epochs, batch size 16, class-weighted BCE, AdamW with decoupled weight decay, cosine annealing, and a fixed decision threshold of 0.5. All search arms share the same splits and initial model seeds. Inner-normalization statistics use only the inner training set. Outer test clips never influence epoch or candidate selection.

The benchmark fits five fixed baselines and four tuned trimodal systems. The latter are GA weights-only, GA hyperparameters-only, joint GA, and joint random search. The default budget is 200 scored candidates per arm per outer fold and three model fits per candidate. Repeated draws consume a scored slot and are refitted. Carried elites retain their fitness. The complete main run therefore requires 12,000 inner model fits plus 45 outer fits. The optional full-cohort release fit performs a separate grouped joint search and adds no rows to the outer-fold prediction file.

To produce the grouped fixed baseline outputs first, add `--baselines-only` to the benchmark command. Continue on the same output path with `--resume` and omit `--baselines-only`. An interrupted search can also resume on that path with the original arguments and `--resume`. Resume validates input hashes, source code, software, hardware, and settings. It reuses verified outer checkpoints and replays candidate scores in proposal order. An interruption inside a candidate restarts that candidate. Use one process per output directory.

`fixed_paired_comparisons.json` compares the fixed bimodal model with audio and equal-weight trimodal fusion. `search_ablation_comparisons.json` compares joint GA with the two restricted GA searches. Both analyses use the same paired source bootstrap as the primary comparisons.

The manuscript staging command reads a completed benchmark and its matching explanation output. It stages an aggregate `revised_results.tex` and the figures it uses. Review the tables, interpretation, and sharing scope before incorporating these assets into the manuscript. The staged results carry no clip identifiers. The source experiment and explanation manifests contain linkable identifiers and remain local.

The run directory contains `run.json`, `splits.json`, `predictions.csv`, per-fold models and training-loss traces, fold normalization, and `search_trials.json` and `search_summary.json` in each fold directory. `metrics.json` summarizes the folds. `paired_comparisons.json` uses pooled clip-level predictions and paired source-cluster resampling. `calibration.json` and `reliability.png` give Brier scores, fixed-bin reliability, group and clip counts, and percentile intervals. These estimates condition on the fitted outer models. The revised XAI command uses held-out predictions and training-only backgrounds, reports modality attribution and local surrogate fidelity, and outputs frame attention and MFCC input plots with generic example names.

The manuscript's constant-probability reference assigns every clip in a fold the positive annotation fraction of that fold's training partition. To reproduce its pooled Brier score, read the training and test counts in `splits.json`. For each fold, sum the squared errors for its positive and background clips at that probability, then divide the total across folds by 171.

## Results provenance

The completed Kaggle run is `c1cd74d3-f24c-42ab-99ba-ebd39dc9d2ad`. Its final archive is `runs/kaggle/avasd_kaggle_final.zip` with SHA-256 `4178da6808a06a2776c785c1902da2ea77fe3f692cf36750662a3a7f7240a88e`. The extracted `benchmark/run.json` records the experiment, input hashes, hardware, and software. The frozen split manifest at `runs/revised-benchmark/splits.json` is the input to `paper/prepare_kaggle_benchmark.py` when rebuilding the Kaggle bundle.

Verification confirmed 200 scored candidates in each of the 20 fold-by-search combinations, the selected configuration against the inner-fold fitness scores, and all 45 checkpoint hashes. Recalculation from 1,539 out-of-fold predictions reproduced the fold summaries, seven paired comparisons, and calibration results. The held-out explanation run replayed all 171 joint GA probabilities within the specified tolerance, using 30 training clips per fold as the reference.

The final mean balanced accuracies were 78.64% for joint GA, 77.00% for joint random search, 71.67% for equal-weight trimodal fusion, and 66.04% for audio alone. The pooled improvement for joint GA over equal weights was 8.31 percentage points with a 95% source-bootstrap interval of 1.78 to 15.54. The intervals against audio alone and joint random search include zero.

`comparison_to_submission.csv` uses the historical input `paper/submitted_benchmark.csv`. The original 80.55% GA aggregate, the earlier 84.11% export, the saved ten-candidate population, and the original speech-review instructions are documented in the local sibling archive `early_autism_screening_archive_2026-12-14`. Its manifest gives the original paths for restoring historical artifacts.

## Audit of the submitted related-work table

The revised Table I describes the scope of relevant studies. The submitted cross-study balanced-accuracy column combined figures with inconsistent populations, tasks, and metrics. The prior entries were checked as follows.

| Submitted row | What the cited research reports |
| --- | --- |
| Tariq et al. | The Bangladesh study is in the *Journal of Medical Internet Research* and collected 159 videos. Its reference to 162 children is to a previous US study. The Bangladesh results report ROC area for two classification stages. [Original paper](https://www.jmir.org/2019/4/e13822/) |
| Washington et al. | The study used head keypoints, a time-distributed CNN and an LSTM for headbanging detection on SSBD. It reports mean F1 of 90.77% across three child-separated folds. The venue is the 2021 CHI Extended Abstracts. [Author manuscript](https://arxiv.org/pdf/2101.03478) · [Proceedings](https://doi.org/10.1145/3411763.3451701) |
| Zunino et al. | The controlled gesture study recruited 40 children and evaluated 39 with usable observations. It used an attention LSTM and reported 32 of 39 detected subjects in its full-data leave-one-subject-out condition. [Conference paper](https://www.researchgate.net/publication/327751352_Video_Gesture_Analysis_for_Autism_Spectrum_Disorder_Detection) |
| Egger et al. | The ResearchKit feasibility paper reports 1,756 families and 4,441 videos. It relates automated behavioral measurements to age and reported autism risk. The submitted 104-sample random forest result could not be verified in that paper. [Original paper](https://www.nature.com/articles/s41746-018-0024-6) |
| Santos et al. | The 43-participant count is supported. Table 3 reports probabilistic neural networks and SVMs for acoustic-prosodic feature combinations. The best SVM row reports 79.1% accuracy, 82.6% sensitivity, and 75.0% specificity, corresponding to 78.8% balanced accuracy from the published rounded rates. [Conference paper](https://musaelab.ca/pdfs/C57.pdf) |
| Bone et al. | The closest matching author paper analyzes acoustic-prosodic, turn-taking, and language features in 29 recorded children and relates them to ADOS severity. Its reported prediction measure is Spearman correlation. The submitted 2015 journal citation and 77.0% balanced accuracy could not be verified. [Author paper](https://sail.usc.edu/publications/files/bone_acoustic.PDF) |
| Abbas et al. | The 2020 validation enrolled 375 children and used parent, video, and clinician modules. The reported comparison uses ROC area and specificity at a fixed sensitivity. The submitted 140-sample, 81.2% balanced-accuracy result could not be verified in that paper. [Original paper](https://www.nature.com/articles/s41598-020-61213-w) |
