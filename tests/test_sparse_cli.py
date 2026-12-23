"""Exercise argument parsing, real data scaling and persisted sparse records on CPU."""
import contextlib
import csv
import io
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from main import main, _restore_progress, _save_progress
from model import BaseTSFMWrapper


class SmallForecast(nn.Module):
    def forward(self, x):
        return x.mean(1, keepdim=True).expand(-1, 2, -1)


class SmallWrapper(BaseTSFMWrapper):
    def _forward_internal(self, x):
        return self.model(x)


class SparseCLIIntegrationTests(unittest.TestCase):
    def test_resume_rejects_unrestricted_pickle_objects(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "progress.pt"
            torch.save({"legacy_model": SmallForecast()}, path)
            with self.assertRaises(pickle.UnpicklingError):
                _restore_progress(path, {}, 8)

    def test_sparse_controls_persist_metrics_and_support(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / "input"
            data_dir.mkdir()
            values = np.arange(200, dtype=np.float32).reshape(100, 2)
            np.save(data_dir / "data.npy", values)
            cases = (
                ("TSA", "relative"),
                ("TSA", "additive"),
                ("SparseRandom", "relative"),
                ("SparseTail", "relative"),
            )
            for attack, mode in cases:
                run_name = "TSA_additive" if mode == "additive" else attack
                wrapper = SmallWrapper(
                    SmallForecast(), 8, 2, 2, is_channel_independent=False,
                    training_strategy="zero_shot",
                )
                argv = ["main.py", "--data_path", str(data_dir),
                        "--model_name", "PatchTST", "--seq_len", "8", "--pred_len", "2",
                        "--attack_method", attack, "--tau", "2", "--attack_max_iter", "3",
                        "--batch_size", "2", "--attack_max_samples", "4",
                        "--output_dir", directory, "--experiment_name", run_name,
                        "--scaling", "series"]
                if mode == "additive":
                    argv.extend(["--tsa_perturbation_mode", mode])
                with patch.object(sys, "argv", argv), patch("torch.cuda.is_available", return_value=False), \
                        patch("main.load_tsfm_wrapper", return_value=wrapper), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    main()
                run = root / run_name / "seed_2026"
                records = [json.loads(line) for line in (run / "sample_metrics.jsonl").read_text().splitlines()]
                self.assertEqual(len(records), 4)
                for record in records:
                    self.assertEqual(record["series_index"], 0)
                    self.assertAlmostEqual(record["delta_mse"], record["adv_mse"] - record["clean_mse"])
                    self.assertLessEqual(record["perturbation_changed_timesteps"], 2)
                    self.assertLessEqual(record["perturbation_changed_elements"], 4)
                    self.assertGreaterEqual(record["query_count"], 16)
                    if mode == "additive":
                        self.assertLessEqual(
                            record["perturbation_standardized_linf"], 0.1 + 1e-6
                        )
                    for space in ("raw", "standardized"):
                        self.assertGreaterEqual(record[f"perturbation_{space}_l2"], record[f"perturbation_{space}_linf"])
                with (run / "selection_frequency.csv").open() as file:
                    frequencies = list(csv.DictReader(file))
                self.assertEqual(sum(int(row["count"]) for row in frequencies), 8)
                if attack == "SparseTail":
                    self.assertEqual([int(row["time_index"]) for row in frequencies if int(row["count"])], [6, 7])
                state = torch.load(run / "progress.pt", map_location="cpu", weights_only=True)
                self.assertEqual(state["selection_masks"].shape, (4, 8))
                self.assertEqual(state["status"], "completed")
                self.assertEqual(state["processed_samples"], 4)
                config = json.loads((run / "config.json").read_text())
                self.assertEqual(config["attack_method"], attack)
                self.assertEqual(config["tsa_perturbation_mode"], mode)

    def test_random_partial_resume_matches_uninterrupted_records(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "input").mkdir()
            np.save(root / "input" / "data.npy", np.arange(200, dtype=np.float32).reshape(100, 2))
            base = ["main.py", "--data_path", str(root / "input"), "--model_name", "PatchTST",
                    "--seq_len", "8", "--pred_len", "2", "--attack_method", "SparseRandom",
                    "--tau", "2", "--batch_size", "2", "--attack_max_samples", "4",
                    "--checkpoint_every", "1", "--target_layers", "model", "--output_dir", directory]

            def execute(name, resume=False, interrupt=False):
                wrapper = SmallWrapper(SmallForecast(), 8, 2, 2,
                                       is_channel_independent=False, training_strategy="zero_shot")
                def stop_after_checkpoint(*args, **kwargs):
                    _save_progress(*args, **kwargs)
                    raise RuntimeError("test interruption")
                with patch.object(sys, "argv", base + ["--experiment_name", name] + (["--resume"] if resume else [])), \
                        patch("torch.cuda.is_available", return_value=False), \
                        patch("main.load_tsfm_wrapper", return_value=wrapper), \
                        patch("main._save_progress", side_effect=stop_after_checkpoint if interrupt else _save_progress), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    main()

            execute("full")
            with self.assertRaisesRegex(RuntimeError, "test interruption"):
                execute("resumed", interrupt=True)
            state = torch.load(root / "resumed/seed_2026/progress.pt", weights_only=True)
            self.assertEqual(state["processed_samples"], 2)
            self.assertIsInstance(state["layer_values"]["model"]["mse"][0], torch.Tensor)
            execute("resumed", resume=True)
            for file in ("sample_metrics.jsonl", "selection_indices.jsonl", "selection_frequency.csv",
                         "selection_cooccurrence.csv", "layer_metrics.csv"):
                self.assertEqual((root / "full/seed_2026" / file).read_text(),
                                 (root / "resumed/seed_2026" / file).read_text())


if __name__ == "__main__":
    unittest.main()
