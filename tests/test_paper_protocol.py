import csv
import json
import tempfile
import unittest
from pathlib import Path
from uuid import UUID

import numpy as np
import torch

from src.data_processing.paper_features import read_cohort, read_landmarks, read_reviewed_intervals
from src.evaluation.paper_protocol import (
    EQUAL_MODEL, GA_MODEL, Experiment, FoldDataset, SmokeDataset, calibration, fit_experiment,
    grouped_splits,
)
from src.models.vision_model import TemporalAttentionPooling
from src.optimization.ga_chromosome import GAChromosome


class PaperProtocolTests(unittest.TestCase):
    def test_paper_width_genes_keep_continuous_values_in_checkpoints(self):
        vector = np.array([0.5] * 7 + [0.26, 0.76])
        chromosome = GAChromosome.from_gene_vector(vector, continuous_widths=True)
        self.assertEqual((chromosome.fusion_hidden1, chromosome.fusion_hidden2), (128, 64))
        restored = GAChromosome.from_dict(chromosome.to_dict())
        np.testing.assert_allclose(restored.to_gene_vector(), vector)

    def test_grouped_inner_folds_never_access_outer_test(self):
        data = SmokeDataset()
        labels = np.array(list(data.labels_map.values()))
        groups = np.array(data.groups)
        outer = grouped_splits(np.arange(len(data)), labels, groups, 2, 42)
        seen = []
        for train, test in outer:
            self.assertFalse(set(groups[train]) & set(groups[test]))
            seen.extend(test)
            for fit, validate in grouped_splits(train, labels, groups, 2, 42):
                self.assertEqual(set(train), set(fit) | set(validate))
                self.assertFalse(set(fit) & set(validate))
                self.assertFalse(set(groups[fit]) & set(groups[validate]))
        self.assertEqual(sorted(seen), list(range(len(data))))

    def test_audio_statistics_only_reflect_training_clips(self):
        data = SmokeDataset()
        data.samples[0]["audio"].fill_(2)
        data.samples[1]["audio"].fill_(4)
        data.samples[2]["audio"].fill_(100)
        fold = FoldDataset(data, [0, 1])
        torch.testing.assert_close(fold.mean, torch.full((40,), 3.0))
        torch.testing.assert_close(fold.std, torch.ones(40))
        replay = FoldDataset(data, statistics=fold.statistics())
        torch.testing.assert_close(fold[2]["audio"], replay[2]["audio"])

    def test_attention_is_zero_for_all_missing_frames(self):
        attention = TemporalAttentionPooling(4)
        values = torch.ones(2, 3, 4)
        mask = torch.tensor([[False, False, False], [True, False, True]])
        pooled, weights = attention(values, mask=mask)
        self.assertEqual(torch.count_nonzero(pooled[0]).item(), 0)
        self.assertEqual(torch.count_nonzero(weights[~mask]).item(), 0)
        self.assertAlmostEqual(weights[1].sum().item(), 1)

    def test_brier_comparison_pairs_predictions_by_clip(self):
        rows = [
            {"clip_id": "a", "source_group": "x", "label": 1, "model": GA_MODEL, "probability": 0.9},
            {"clip_id": "b", "source_group": "x", "label": 0, "model": GA_MODEL, "probability": 0.1},
            {"clip_id": "b", "source_group": "x", "label": 0, "model": EQUAL_MODEL, "probability": 0.5},
            {"clip_id": "a", "source_group": "x", "label": 1, "model": EQUAL_MODEL, "probability": 0.5},
        ]
        result = calibration(rows)
        self.assertAlmostEqual(result["ga_brier"], 0.01)
        self.assertAlmostEqual(result["equal_brier"], 0.25)
        self.assertEqual(result["source_count"], 1)

    def test_input_validation_requires_review_and_matching_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            intervals = root / "speech.csv"
            intervals.write_text("clip_id,start_seconds,end_seconds\nsample_0_2,,\n", encoding="utf-8")
            self.assertEqual(read_reviewed_intervals(intervals, {"sample_0_2"}), {"sample_0_2": []})
            with self.assertRaisesRegex(ValueError, "missing"):
                read_reviewed_intervals(intervals, {"sample_0_2", "other_0_2"})

            indices = root / "landmarks.json"
            indices.write_text(json.dumps({"eyes": list(range(32)), "lips": list(range(32, 68)),
                                           "brows": list(range(68, 92))}), encoding="utf-8")
            self.assertEqual(read_landmarks(indices), list(range(92)))

            cohort = root / "cohort.csv"
            labels = root / "labels.csv"
            cohort.write_text("clip_id,source_group,label\nsample_0_2,sample,0\n", encoding="utf-8")
            labels.write_text("Video_ID,Background,Behavior\nsample_0_2,0,1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "disagrees"):
                read_cohort(cohort, labels)

    def test_smoke_writes_all_model_predictions_and_matched_searches(self):
        torch.set_num_threads(1)
        data = SmokeDataset()
        experiment = Experiment(epochs=1, outer_folds=2, inner_folds=2, population=4, generations=1, device="cpu")
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "smoke"
            fit_experiment(data, output, experiment, test_run=True)
            with (output / "predictions.csv").open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), len(data) * 9)
            self.assertEqual(len({(r["clip_id"], r["model"]) for r in rows}), len(rows))
            searches = json.loads((output / "fold_01" / "search_trials.json").read_text(encoding="utf-8"))
            self.assertEqual(set(searches), {"ga_weights", "ga_hyperparameters", "ga", "random_joint"})
            self.assertTrue(all(len(trials) == 6 for trials in searches.values()))
            for trial in searches["ga_weights"]:
                self.assertAlmostEqual(trial["learning_rate"], 0.001)
                self.assertEqual((trial["fusion_hidden1"], trial["fusion_hidden2"]), (128, 32))
            for trial in searches["ga_hyperparameters"]:
                self.assertEqual([trial[key] for key in ("w_vision", "w_audio", "w_text")], [1, 1, 1])
            self.assertTrue((output / "paired_comparisons.json").is_file())
            self.assertTrue((output / "fold_01" / "ga.pt").is_file())
            self.assertTrue((output / "calibration.json").is_file())
            run = json.loads((output / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(run["status"], "complete")
            self.assertEqual(run["result_kind"], "synthetic_smoke_test")
            self.assertEqual(UUID(run["run_id"]).version, 4)


if __name__ == "__main__":
    unittest.main()
