import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from analyze_experiments import (
    compare_paired_defense,
    compare_runs,
    load_run,
    write_paired_defense_report,
    write_report,
)


def make_run(root: Path, model: str, frequencies: list[float], epsilon: float = 0.1) -> Path:
    run = root / model
    run.mkdir()
    config = {
        "model_name": model, "dataset": "ETTh1", "train_ratio": 0.7, "val_ratio": 0.1,
        "seq_len": 4, "pred_len": 2, "attack_method": "TSA", "tau": 2,
        "epsilon": epsilon, "attack_max_iter": 3, "seed": 2026,
        "target_layers": "auto", "max_depth": 2,
    }
    (run / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run / "metrics.json").write_text(json.dumps({
        "final/clean_mse": 1.0, "final/adv_mse": 1.2,
        "final/degradation": 0.2, "evaluated_samples": 2,
    }), encoding="utf-8")
    with (run / "selection_frequency.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["time_index", "count", "frequency"])
        for index, frequency in enumerate(frequencies):
            writer.writerow([index, int(frequency * 2), frequency])
    with (run / "selection_cooccurrence.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["time_index_a", "time_index_b", "count", "frequency"])
        writer.writerow([0, 1, 1, 0.5])
    with (run / "layer_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["layer", "mse", "cos_dist", "norm_ratio", "l_inf"])
        writer.writerows([["encoder", 0.1, 0, 1, 0.2], ["head", 0.4, 0, 1, 0.5]])
    records = [
        {"dataset_index": 2, "degradation": 0.1, "query_count": 10, "selection_history": [[0]]},
        {"dataset_index": 7, "degradation": 0.3, "query_count": 14, "selection_history": [[1], [0, 1]]},
    ]
    (run / "sample_metrics.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    return run


class ExperimentAnalysisTests(unittest.TestCase):
    def test_comparison_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = [load_run(make_run(root, "A", [0.1, 0.4, 0.3, 0.2])),
                    load_run(make_run(root, "B", [0.2, 0.3, 0.4, 0.1]))]
            report = compare_runs(runs, top_k=2)
            output = root / "comparison"
            write_report(report, output)

            self.assertEqual(report["runs"][0]["mean_query_count"], 12.0)
            self.assertEqual(report["runs"][0]["largest_mse_jump"]["to"], "head")
            self.assertEqual(report["pairwise"][0]["shared_top_indices"], [1, 2])
            self.assertTrue((output / "comparison.json").is_file())
            self.assertTrue((output / "summary.csv").is_file())
            self.assertTrue((output / "comparison.md").is_file())

    def test_protocol_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = [load_run(make_run(root, "A", [0.1, 0.2])),
                    load_run(make_run(root, "B", [0.1, 0.2], epsilon=0.2))]
            with self.assertRaisesRegex(ValueError, "epsilon"):
                compare_runs(runs)

    def test_relative_and_additive_protocols_cannot_be_mixed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            relative = make_run(root, "relative", [0.1, 0.2])
            additive = make_run(root, "additive", [0.1, 0.2])
            config_path = additive / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["tsa_perturbation_mode"] = "additive"
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "tsa_perturbation_mode"):
                compare_runs([load_run(relative), load_run(additive)])

    def test_legacy_protocol_defaults_to_relative(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = make_run(root, "legacy", [0.1, 0.2])
            explicit = make_run(root, "explicit", [0.1, 0.2])
            config_path = explicit / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["tsa_perturbation_mode"] = "relative"
            config_path.write_text(json.dumps(config), encoding="utf-8")

            report = compare_runs([load_run(legacy), load_run(explicit)])
            self.assertEqual(len(report["runs"]), 2)

    def test_paired_defense_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            standard_path = make_run(root, "standard", [0.1, 0.4])
            defense_path = make_run(root, "defense", [0.2, 0.3])
            for path, offset in ((standard_path, 0.0), (defense_path, -0.1)):
                records = [
                    {"dataset_index": 2, "clean_mse": 1.0, "adv_mse": 1.3 + offset,
                     "degradation": 0.3 + offset, "selection_history": [[0, 1]]},
                    {"dataset_index": 7, "clean_mse": 2.0, "adv_mse": 2.2 + offset,
                     "degradation": 0.1 + offset / 2, "selection_history": [[1]]},
                ]
                (path / "sample_metrics.jsonl").write_text(
                    "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
                )
            report = compare_paired_defense(
                load_run(standard_path), load_run(defense_path), bootstrap_samples=100
            )
            output = root / "paired"
            write_paired_defense_report(report, output)

            self.assertEqual(report["improved_count"], 2)
            self.assertAlmostEqual(report["mean_defense_effect"], 0.1)
            self.assertTrue((output / "paired_sample_analysis.csv").is_file())
            self.assertTrue((output / "defense_effect_histogram.png").is_file())


if __name__ == "__main__":
    unittest.main()
