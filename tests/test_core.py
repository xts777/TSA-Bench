import csv
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from transformers import T5Config, T5EncoderModel


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from attacker import LayerMetricAccumulator, TSAttacker, TSFMObserver
import activation_patching as activation_patching_module
from activation_patching import (
    chunk_shuffle_context,
    ensure_output_available,
    evaluate_patch_batch,
    load_or_create_manifest,
    nearest_nonoverlapping_same_series_donors,
    resolve_patch_interaction_pairs,
    series_train_std_epsilon,
    spaced_test_indices,
    summarize_rows,
)
from data import SeriesStandardScaler, StandardScaler, TSDataset
from main import (
    _perturbation_metrics,
    MetricAccumulator,
    SelectionAccumulator,
    _sparse_time_augmentation,
    _restore_progress,
    _sample_indices,
    _save_progress,
    load_config_defaults,
    parse_args,
    save_experiment_outputs,
)
from model import MOMENTWrapper, TimerWrapper, TimesFMWrapper, load_tsfm_wrapper


class PerturbationMetricTests(unittest.TestCase):
    def test_series_train_std_epsilon_uses_train_prefix_and_shared_scaler(self):
        scaled = np.array([[0.0, 0.0], [2.0, 4.0], [4.0, 8.0], [100.0, 100.0]])
        epsilon_scaled, epsilon_raw, train_std_raw, train_length = series_train_std_epsilon(
            scaled, train_ratio=0.75, epsilon_fraction=0.1,
            shared_scaler_std=np.array([10.0, 5.0]),
        )

        np.testing.assert_allclose(epsilon_scaled, [0.1 * np.std([0.0, 2.0, 4.0]), 0.1 * np.std([0.0, 4.0, 8.0])])
        np.testing.assert_allclose(train_std_raw, [np.std([0.0, 2.0, 4.0]) * 10.0, np.std([0.0, 4.0, 8.0]) * 5.0])
        np.testing.assert_allclose(epsilon_raw, 0.1 * train_std_raw)
        self.assertEqual(train_length, 3)

    def test_series_train_std_epsilon_rejects_invalid_scale(self):
        with self.assertRaisesRegex(ValueError, "strictly between"):
            series_train_std_epsilon(np.ones((10, 2)), 1.0, 0.1, np.ones(2))

    def test_actual_changes_and_raw_scale(self):
        scaler = StandardScaler()
        scaler.mean = np.array([100., -30.])
        scaler.std = np.array([2., 4.])
        clean = torch.zeros(2, 3, 2)
        adversarial = clean.clone()
        adversarial[0, 1] = torch.tensor([3., 4.])
        metrics = _perturbation_metrics(clean, adversarial, scaler)
        self.assertEqual(metrics["perturbation_changed_elements"].tolist(), [2, 0])
        self.assertEqual(metrics["perturbation_changed_timesteps"].tolist(), [1, 0])
        self.assertEqual(metrics["perturbation_standardized_linf"].tolist(), [4., 0.])
        self.assertEqual(metrics["perturbation_standardized_l2"].tolist(), [5., 0.])
        self.assertEqual(metrics["perturbation_raw_linf"].tolist(), [16., 0.])
        self.assertAlmostEqual(metrics["perturbation_raw_l2"][0].item(), 292 ** 0.5, places=5)


class IdentityModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.identity = nn.Identity()

    def forward(self, x):
        return self.identity(x)


class TwoLayerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(1, 1, bias=False)
        self.head = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.encoder.weight.fill_(2.0)
            self.head.weight.fill_(3.0)

    def forward(self, x):
        return self.head(self.encoder(x))


class ResidualBranchForecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = nn.Identity()

    def forward(self, x):
        attacked_skip = x[:, :1]
        return attacked_skip + self.branch(attacked_skip)


class TupleLayerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Identity()

    def forward(self, x):
        hidden, auxiliary = self.encoder(x), torch.zeros_like(x)
        return hidden + auxiliary


class TinyT5Wrapper(nn.Module):
    def __init__(self):
        super().__init__()
        config = T5Config(
            vocab_size=32,
            d_model=32,
            d_kv=8,
            d_ff=64,
            num_layers=8,
            num_heads=4,
            dropout_rate=0.0,
        )
        self.encoder = T5EncoderModel(config).encoder

    def forward(self, x):
        mask = torch.ones(x.shape[:2], dtype=torch.long, device=x.device)
        return self.encoder(inputs_embeds=x, attention_mask=mask).last_hidden_state


class TinyZeroShotForecaster(nn.Module):
    def __init__(self, pred_len):
        super().__init__()
        self.branch = nn.Identity()
        self.pred_len = pred_len
        self.training_strategy = "zero_shot"
        self.is_channel_independent = False

    def forward(self, x):
        representation = self.branch(x)
        forecast = representation.mean(dim=1, keepdim=True)
        return forecast.expand(-1, self.pred_len, -1)


class FlattenChannelForecaster(nn.Module):
    """Mimic channel-independent models that flatten batch×channels internally."""

    def __init__(self, pred_len):
        super().__init__()
        self.branch = nn.Identity()
        self.pred_len = pred_len
        # Attack metadata can classify the model differently from its internal
        # representation path (as with MOMENT's encoder).
        self.is_channel_independent = False

    def forward(self, x):
        batch, seq_len, channels = x.shape
        flattened = x.transpose(1, 2).reshape(batch * channels, seq_len, 1)
        hidden = self.branch(flattened)
        forecast = hidden.mean(dim=1, keepdim=True).expand(-1, self.pred_len, -1)
        return forecast.reshape(batch, channels, self.pred_len).transpose(1, 2)


class FixedPerturbationAttacker:
    def __init__(self):
        self.last_selected_mask = None
        self.last_query_counts = None
        self.targets = []

    def attack(self, x, target):
        self.targets.append(target.detach().clone())
        self.last_selected_mask = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
        self.last_selected_mask[:, 0] = True
        self.last_query_counts = torch.full(
            (x.shape[0],), 5, dtype=torch.int64, device=x.device
        )
        weights = torch.zeros_like(x)
        weights[:, 0] = 0.5
        return weights

    def apply_perturbation(self, x, perturbation):
        return x * (1 + perturbation)


class SpacedWindowDataset:
    def __init__(self, valid_indices):
        self.valid_indices = valid_indices

    def __len__(self):
        return len(self.valid_indices)


class ActivationPatchingRunnerTests(unittest.TestCase):
    def test_etth2_activation_patch_configs_share_protocol_and_manifest(self):
        config_dir = Path(__file__).resolve().parents[1] / "configs" / "etth2"
        configs = [
            load_config_defaults(str(config_dir / f"{name}_activation_patch.json"))
            for name in ("patchtst", "itransformer", "moment_small")
        ]

        for config in configs:
            self.assertEqual(config["dataset"], "ETTh2")
            self.assertEqual((config["seq_len"], config["pred_len"]), (96, 96))
            self.assertEqual((config["tau"], config["epsilon"], config["attack_max_iter"]), (9, 0.1, 20))
            self.assertEqual(config["attack_max_samples"], 8)
            self.assertEqual(
                config["sample_manifest"], "results/manifests/etth2_activation_patch_8.json"
            )
            self.assertIsNone(config["checkpoint_path"])
        self.assertEqual(configs[0]["target_layers"].split(",")[0],
                         "model.backbone.encoder.layers.2.self_attn")
        self.assertEqual(configs[1]["target_layers"].split(",")[-1], "model.projection")
        self.assertEqual(configs[2]["model_id"], "AutonLab/MOMENT-1-small")

    def test_runner_writes_paired_artifacts_on_synthetic_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / "synthetic.csv"
            with data_path.open("w", newline="", encoding="utf-8") as data_file:
                writer = csv.writer(data_file)
                writer.writerow([f"value_{j}" for j in range(7)])
                writer.writerows([(i + j) % 19 + i / 100 for j in range(7)] for i in range(300))
            args = types.SimpleNamespace(
                mode="auto",
                attack_method="TSA",
                attack_max_samples=2,
                seed=2026,
                data_path=str(data_path),
                dataset=None,
                output_dir=directory,
                experiment_name="cpu_integration",
                sample_manifest=None,
                seq_len=4,
                pred_len=2,
                train_ratio=0.7,
                val_ratio=0.1,
                scaling="shared",
                model_name="SyntheticForecaster",
                checkpoint_path=None,
                model_id=None,
                target_layers="branch",
                max_depth=None,
                tau=1,
                epsilon=0.1,
                tsa_perturbation_mode="additive",
                support_policy="early",
                attack_max_iter=1,
                tsa_candidate_batch_size=2,
                donor_activation_control=True,
                zero_activation_ablation=True,
                reoptimize_attack_under_zero_ablation=True,
                input_corruption="tsa_sparse",
                chunk_size=2,
            )
            model = TinyZeroShotForecaster(pred_len=args.pred_len)
            with (
                patch.object(activation_patching_module, "parse_args", return_value=args),
                patch.object(activation_patching_module, "load_tsfm_wrapper", return_value=model),
                patch.object(activation_patching_module, "_resolve_target_layers", return_value=["branch"]),
            ):
                activation_patching_module.run()
                args.input_corruption = "chunk_shuffle"
                args.experiment_name = "cpu_chunk_shuffle"
                args.support_policy = "tsa"
                args.reoptimize_attack_under_zero_ablation = False
                args.tsa_perturbation_mode = "relative"
                args.tsa_epsilon_reference = "series_train_std"
                activation_patching_module.run()

            run_dir = Path(directory) / "cpu_integration_activation_patching" / "seed_2026"
            with (run_dir / "activation_patching.csv").open(encoding="utf-8") as result_file:
                rows = list(csv.DictReader(result_file))
            manifest = json.loads((run_dir / "sample_manifest.json").read_text(encoding="utf-8"))
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))

            self.assertEqual(len(rows), 2)
            self.assertEqual(manifest["indices"], [int(row["dataset_index"]) for row in rows])
            self.assertEqual(summary["samples"], 2)
            self.assertEqual(metadata["device"], "cpu")
            self.assertEqual(metadata["dataset"], args.data_path)
            self.assertEqual(metadata["model"], "SyntheticForecaster")
            self.assertEqual(metadata["attack"]["perturbation_mode"], "additive")
            self.assertEqual(metadata["attack"]["support_policy"], "early")
            self.assertTrue(metadata["donor_activation_control"]["enabled"])
            self.assertTrue(metadata["zero_activation_ablation"])
            self.assertTrue(metadata["reoptimize_attack_under_zero_ablation"])
            self.assertEqual(len(metadata["donor_activation_control"]["mapping"]), 2)
            self.assertEqual(len(metadata["scaler"]["mean"]), 7)
            self.assertTrue(all(value > 0 for value in metadata["scaler"]["std"]))
            self.assertLessEqual(
                summary["mean_metrics"]["perturbation_scaled_linf"], 0.1 + 1e-6
            )
            self.assertIn("branch.recovery_fraction", rows[0])
            self.assertNotIn("branch.reverse_patched_mse_scaled", rows[0])
            self.assertAlmostEqual(
                float(rows[0]["branch.sham_patched_mse_scaled"]),
                float(rows[0]["adv_mse_scaled"]),
                places=7,
            )
            self.assertLess(float(rows[0]["branch.sham_prediction_distance_scaled"]), 1e-12)
            self.assertIn("query_count", rows[0])
            self.assertEqual(json.loads(rows[0]["selected_time_indices"]), [0])
            self.assertIn("branch.donor_patched_mse_scaled", rows[0])
            self.assertIn("branch.clean_vs_donor_recovery_contrast_scaled", rows[0])
            self.assertIn("branch.donor_activation_relative_l2", rows[0])
            self.assertIn("branch.donor_clean_forecast_distance_scaled", rows[0])
            self.assertIn("branch.adaptive_zero_delta_mse_scaled", rows[0])
            self.assertIn("branch.adaptive_zero_query_count", rows[0])
            self.assertIsNotNone(
                summary["layers"]["branch"]["donor_activation_cosine_similarity"]
            )
            shuffle_dir = Path(directory) / "cpu_chunk_shuffle_activation_patching" / "seed_2026"
            with (shuffle_dir / "activation_patching.csv").open(encoding="utf-8") as result_file:
                shuffle_rows = list(csv.DictReader(result_file))
            shuffle_metadata = json.loads(
                (shuffle_dir / "metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(shuffle_metadata["attack"]["name"], "chunk_shuffle_reference")
            self.assertEqual(shuffle_metadata["attack"]["chunk_size"], 2)
            self.assertIsNone(shuffle_metadata["attack"]["epsilon"])
            self.assertTrue(all(row["input_corruption"] == "chunk_shuffle" for row in shuffle_rows))
            self.assertTrue(all(row["query_count"] == "0" for row in shuffle_rows))

    def test_donor_windows_are_nearest_unselected_and_nonoverlapping(self):
        dataset = SpacedWindowDataset([
            (0, 0), (0, 10), (0, 20), (0, 30), (0, 40),
            (0, 100), (0, 110), (0, 120), (1, 0), (1, 10), (1, 20),
        ])
        donors = nearest_nonoverlapping_same_series_donors(dataset, [2, 5, 10], window=10)

        self.assertEqual(donors, {2: 3, 5: 6, 10: 9})
        for index, donor in donors.items():
            self.assertEqual(dataset.valid_indices[index][0], dataset.valid_indices[donor][0])
            self.assertGreaterEqual(
                abs(dataset.valid_indices[index][1] - dataset.valid_indices[donor][1]), 10
            )

        with self.assertRaisesRegex(ValueError, "unselected, non-overlapping window"):
            nearest_nonoverlapping_same_series_donors(
                SpacedWindowDataset([(0, 20)]), [0], window=10
            )

    def test_outputs_are_never_silently_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            ensure_output_available(run_dir)
            (run_dir / "activation_patching.csv").write_text("previous run", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "new --experiment_name"):
                ensure_output_available(run_dir)

    def test_summary_aggregates_paired_rows_and_keeps_missing_metrics_null(self):
        rows = [
            {"clean_mse_scaled": 1.0, "adv_mse_scaled": 2.0,
             "layer_a.patched_mse_scaled": 1.5,
             "layer_a.recovery_mse_scaled": 0.5,
             "layer_a.patched_clean_forecast_mse_scaled": 0.25,
             "layer_a.recovery_fraction": 0.5},
            {"clean_mse_scaled": 3.0, "adv_mse_scaled": 5.0,
             "layer_a.patched_mse_scaled": 4.0,
             "layer_a.recovery_mse_scaled": 1.0,
             "layer_a.patched_clean_forecast_mse_scaled": 0.75,
             "layer_a.recovery_fraction": 0.5},
        ]
        summary = summarize_rows(rows, ["layer_a", "layer_b"])

        self.assertEqual(summary["samples"], 2)
        self.assertEqual(summary["mean_metrics"]["clean_mse_scaled"], 2.0)
        self.assertEqual(summary["layers"]["layer_a"]["recovery_mse_scaled"], 0.75)
        self.assertEqual(
            summary["layers"]["layer_a"]["patched_clean_forecast_mse_scaled"], 0.5
        )
        self.assertEqual(summary["patch_interactions"], {})
        self.assertIsNone(summary["layers"]["layer_b"]["recovery_fraction"])

    def test_summary_aggregates_factorial_patch_interaction(self):
        rows = [
            {"block_a__AND__block_b.factorial_interaction_mse_scaled": -0.2},
            {"block_a__AND__block_b.factorial_interaction_mse_scaled": 0.4},
        ]
        summary = summarize_rows(rows, [])
        self.assertAlmostEqual(
            summary["patch_interactions"]["block_a__AND__block_b"][
                "factorial_interaction_mse_scaled"
            ],
            0.1,
        )

    def test_predeclared_attention_and_control_branches_patch_on_cpu(self):
        branches_by_model = {
            "PatchTST": [
                "model.model.backbone.encoder.layers.2.self_attn",
                "model.model.backbone.encoder.layers.2.ff",
            ],
            "iTransformer": [
                "model.encoder.attn_layers.1.attention",
                "model.encoder.attn_layers.1.conv2",
            ],
        }
        aliases_by_model = {
            "PatchTST": (
                "model.backbone.encoder.layers.2.self_attn",
                "model.backbone.encoder.layers.2.ff",
            ),
            "iTransformer": (
                "encoder.attn_layers.1.attention",
                "encoder.attn_layers.1.conv2",
            ),
        }
        x = torch.zeros(1, 96, 7)
        for model_name, branches in branches_by_model.items():
            with self.subTest(model=model_name):
                model = load_tsfm_wrapper(model_name, 96, 96, 7).eval()
                observer = TSFMObserver(model, branches)
                expected = model(x)
                activations = observer.capture_activations(x)
                self.assertEqual(set(activations), set(branches))
                for branch in branches:
                    actual = observer.forward_with_activation_patch(
                        x, branch, activations[branch]
                    )
                    self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6))
                joint_actual = observer.forward_with_activation_patches(
                    x, {branch: activations[branch] for branch in branches}
                )
                self.assertTrue(torch.allclose(joint_actual, expected, atol=1e-6, rtol=1e-6))
                self.assertFalse(observer.hooks)
                self.assertEqual(
                    resolve_patch_interaction_pairs(
                        model, [aliases_by_model[model_name]], branches
                    ),
                    [tuple(branches)],
                )

    def test_itransformer_full_sublayer_outputs_patch_on_cpu(self):
        branches = [
            "model.encoder.attn_layers.1.attention_output_dropout",
            "model.encoder.attn_layers.1.ffn_output_dropout",
        ]
        model = load_tsfm_wrapper("iTransformer", 96, 96, 7).eval()
        x = torch.randn(1, 96, 7)
        expected = model(x)
        observer = TSFMObserver(model, branches)

        self.assertFalse(any("output_dropout" in key for key in model.state_dict()))

        activations = observer.capture_activations(x)

        self.assertEqual(set(activations), set(branches))
        for branch in branches:
            with self.subTest(branch=branch):
                actual = observer.forward_with_activation_patch(x, branch, activations[branch])
                self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6))

        pair = resolve_patch_interaction_pairs(
            model,
            [[
                "encoder.attn_layers.1.attention_output_dropout",
                "encoder.attn_layers.1.ffn_output_dropout",
            ]],
            branches,
        )
        self.assertEqual(pair, [tuple(branches)])

    def test_itransformer_post_residual_norm_states_patch_on_cpu(self):
        branches = [
            "model.encoder.attn_layers.1.norm1",
            "model.encoder.attn_layers.1.norm2",
        ]
        model = load_tsfm_wrapper("iTransformer", 96, 96, 7).eval()
        x = torch.randn(1, 96, 7)
        x_adv = x.clone()
        x_adv[:, -9:, :] += 3.0
        observer = TSFMObserver(model, branches)

        clean_activations = observer.capture_activations(x)
        attacked_activations = observer.capture_activations(x_adv)
        attacked_prediction = model(x_adv)

        self.assertEqual(set(clean_activations), set(branches))
        self.assertEqual(set(attacked_activations), set(branches))
        self.assertEqual(clean_activations[branches[0]].shape, clean_activations[branches[1]].shape)
        self.assertFalse(torch.allclose(
            clean_activations[branches[0]], clean_activations[branches[1]], atol=1e-6, rtol=1e-6
        ))
        for branch in branches:
            with self.subTest(branch=branch):
                sham = observer.forward_with_activation_patch(
                    x_adv, branch, attacked_activations[branch]
                )
                patched = observer.forward_with_activation_patch(
                    x_adv, branch, clean_activations[branch]
                )
                self.assertTrue(torch.allclose(sham, attacked_prediction, atol=1e-6, rtol=1e-6))
                self.assertTrue(torch.isfinite(patched).all())

        pair = resolve_patch_interaction_pairs(
            model,
            [[
                "encoder.attn_layers.1.norm1",
                "encoder.attn_layers.1.norm2",
            ]],
            branches,
        )
        self.assertEqual(pair, [tuple(branches)])

    def test_moment_t5_attention_and_ffn_branch_paths_patch_on_cpu(self):
        branches = [
            "encoder.block.7.layer.0.SelfAttention",
            "encoder.block.7.layer.1.DenseReluDense",
        ]
        model = TinyT5Wrapper().eval()
        observer = TSFMObserver(model, branches)
        x = torch.randn(1, 12, 32)
        expected = model(x)
        activations = observer.capture_activations(x)
        self.assertEqual(set(activations), set(branches))
        aliases = [
            ("encoder.block.7.layer.0.SelfAttention", "encoder.block.7.layer.1.DenseReluDense")
        ]
        self.assertEqual(
            resolve_patch_interaction_pairs(model, aliases, branches), [tuple(branches)]
        )

        for branch in branches:
            actual = observer.forward_with_activation_patch(x, branch, activations[branch])
            self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6))
        self.assertFalse(observer.hooks)

    def test_spaced_manifest_windows_do_not_overlap_within_series(self):
        dataset = SpacedWindowDataset([(0, i) for i in range(10)] + [(1, i) for i in range(5)])
        indices = spaced_test_indices(dataset, limit=20, window=3)
        starts = [dataset.valid_indices[index] for index in indices]
        for series_id in (0, 1):
            same_series = [start for current_series, start in starts if current_series == series_id]
            self.assertTrue(all(b - a >= 3 for a, b in zip(same_series, same_series[1:])))

    def test_manifest_is_reused_and_rejects_overlapping_windows(self):
        dataset = SpacedWindowDataset([(0, i) for i in range(12)])
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory) / "manifest.json"
            context = {"dataset": "ETTh1", "seq_len": 96, "pred_len": 96}
            generated = load_or_create_manifest(
                dataset, limit=4, window=3, path=manifest_path, context=context
            )
            reused = load_or_create_manifest(
                dataset, limit=4, window=3, path=manifest_path, context=context
            )
            self.assertEqual(generated, reused)
            with self.assertRaisesRegex(ValueError, "dataset does not match"):
                load_or_create_manifest(
                    dataset,
                    limit=4,
                    window=3,
                    path=manifest_path,
                    context={"dataset": "ETTh2"},
                )
            with self.assertRaisesRegex(ValueError, "dataset_manifest_sha256 does not match"):
                load_or_create_manifest(
                    dataset,
                    limit=4,
                    window=3,
                    path=manifest_path,
                    context={"dataset": "ETTh1", "dataset_manifest_sha256": "changed"},
                )

            manifest_path.write_text(
                '{"dataset_size": 12, "indices": [1, 2]}', encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "overlapping"):
                load_or_create_manifest(dataset, limit=4, window=3, path=manifest_path)

    def test_evaluator_reports_error_recovery_for_each_layer(self):
        model = TwoLayerModel().eval()
        attacker = FixedPerturbationAttacker()
        observer = TSFMObserver(model, ["encoder", "head"])
        x = torch.ones(1, 3, 1)
        y = torch.zeros_like(x)

        scaler = SeriesStandardScaler()
        scaler.mean = np.array([[10.0], [20.0]])
        scaler.std = np.array([[2.0], [4.0]])
        donor_x = torch.full_like(x, 2.0)
        rows = evaluate_patch_batch(
            model,
            attacker,
            observer,
            x,
            y,
            ["encoder", "head"],
            scaler=scaler,
            series_ids=[1],
            donor_activations=[observer.capture_activations(donor_x)],
            donor_clean_predictions=[model(donor_x)],
            donor_indices=[7],
            patch_interaction_pairs=[("encoder", "head")],
        )

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["selected_timesteps"], 1)
        self.assertEqual(row["query_count"], 5)
        self.assertEqual(row["perturbation_changed_timesteps"], 1)
        self.assertEqual(row["perturbation_changed_elements"], 1)
        self.assertAlmostEqual(row["perturbation_scaled_linf"], 0.5)
        self.assertAlmostEqual(row["perturbation_raw_linf"], 2.0)
        self.assertAlmostEqual(row["perturbation_raw_l2"], 2.0)
        self.assertGreater(row["delta_mse_scaled"], 0)
        self.assertAlmostEqual(row["encoder.recovery_fraction"], 1.0)
        self.assertAlmostEqual(row["head.recovery_fraction"], 1.0)
        self.assertEqual(row["encoder.donor_dataset_index"], 7)
        self.assertTrue(np.isfinite(row["encoder.donor_recovery_mse_scaled"]))
        self.assertTrue(np.isfinite(row["encoder.clean_vs_donor_recovery_contrast_scaled"]))
        self.assertTrue(np.isfinite(row["encoder.donor_activation_relative_l2"]))
        self.assertTrue(np.isfinite(row["encoder.donor_activation_cosine_similarity"]))
        self.assertTrue(np.isfinite(row["encoder.donor_clean_forecast_distance_scaled"]))
        self.assertTrue(np.isfinite(row["encoder.donor_patch_source_forecast_distance_scaled"]))
        self.assertNotIn("encoder.reverse_patched_mse_scaled", row)
        self.assertAlmostEqual(row["encoder.patched_clean_forecast_mse_scaled"], 0.0)
        self.assertAlmostEqual(row["head.patched_clean_forecast_mse_scaled"], 0.0)
        pair_key = "encoder__AND__head"
        self.assertTrue(np.isfinite(row[f"{pair_key}.factorial_interaction_mse_scaled"]))
        self.assertAlmostEqual(row[f"{pair_key}.joint_patched_mse_scaled"], row["clean_mse_scaled"])
        self.assertAlmostEqual(row[f"{pair_key}.joint_sham_mse_scaled"], row["adv_mse_scaled"])
        self.assertAlmostEqual(row[f"{pair_key}.joint_sham_prediction_distance_scaled"], 0.0)
        self.assertAlmostEqual(
            row[f"{pair_key}.candidate_clean_control_attacked_mse_scaled"],
            row["adv_mse_scaled"],
        )
        self.assertAlmostEqual(
            row[f"{pair_key}.candidate_clean_control_attacked_recovery_mse_scaled"],
            0.0,
        )
        self.assertAlmostEqual(
            row[f"{pair_key}.candidate_clean_control_attacked_clean_forecast_distance_scaled"],
            3.0,
        )
        self.assertAlmostEqual(
            row[f"{pair_key}.downstream_control_recompute_benefit_mse_scaled"],
            15.0,
        )
        self.assertAlmostEqual(
            row[f"{pair_key}.downstream_control_recompute_clean_distance_change_scaled"],
            3.0,
        )
        expected_interaction = (
            row[f"{pair_key}.joint_patched_mse_scaled"]
            - row["encoder.patched_mse_scaled"]
            - row["head.patched_mse_scaled"]
            + row["adv_mse_scaled"]
        )
        self.assertAlmostEqual(
            row[f"{pair_key}.factorial_interaction_mse_scaled"], expected_interaction
        )
        self.assertFalse(observer.hooks)

    def test_target_error_reduction_and_clean_forecast_distance_are_distinct(self):
        model = ResidualBranchForecaster().eval()
        attacker = FixedPerturbationAttacker()
        observer = TSFMObserver(model, ["branch"])
        x = torch.ones(1, 3, 1)
        y = torch.full((1, 1, 1), 2.0)

        row = evaluate_patch_batch(model, attacker, observer, x, y, ["branch"])[0]

        self.assertAlmostEqual(row["clean_mse_scaled"], 0.0)
        self.assertAlmostEqual(row["adv_mse_scaled"], 1.0)
        self.assertAlmostEqual(row["branch.patched_mse_scaled"], 0.25)
        self.assertAlmostEqual(row["branch.recovery_mse_scaled"], 0.75)
        self.assertAlmostEqual(row["branch.patched_clean_forecast_mse_scaled"], 0.25)

    def test_attack_objective_selects_clean_forecast_or_ground_truth_reference(self):
        model = ResidualBranchForecaster().eval()
        observer = TSFMObserver(model, ["branch"])
        x = torch.ones(1, 3, 1)
        y = torch.full((1, 1, 1), 5.0)

        clean_attacker = FixedPerturbationAttacker()
        clean_row = evaluate_patch_batch(
            model, clean_attacker, observer, x, y, ["branch"]
        )[0]
        target_attacker = FixedPerturbationAttacker()
        target_row = evaluate_patch_batch(
            model, target_attacker, observer, x, y, ["branch"],
            attack_objective="target_mse_increase",
            reoptimize_attack_under_zero_ablation=True,
        )[0]

        torch.testing.assert_close(clean_attacker.targets[0], model(x))
        self.assertEqual(clean_row["attack_objective"], "clean_forecast_divergence")
        torch.testing.assert_close(target_attacker.targets[0], y)
        torch.testing.assert_close(target_attacker.targets[1], y)
        self.assertEqual(target_row["attack_objective"], "target_mse_increase")

    def test_zero_ablation_reports_clean_cost_and_attack_delta_change(self):
        model = ResidualBranchForecaster().eval()
        attacker = FixedPerturbationAttacker()
        observer = TSFMObserver(model, ["branch"])
        x = torch.ones(1, 3, 1)
        y = torch.full((1, 1, 1), 2.0)

        row = evaluate_patch_batch(
            model, attacker, observer, x, y, ["branch"], zero_activation_ablation=True
        )[0]

        self.assertAlmostEqual(row["branch.clean_mse_zero_ablation_scaled"], 1.0)
        self.assertAlmostEqual(row["branch.adv_mse_zero_ablation_scaled"], 0.25)
        self.assertAlmostEqual(row["branch.delta_mse_zero_ablation_scaled"], -0.75)
        self.assertAlmostEqual(row["branch.clean_cost_zero_ablation_scaled"], 1.0)
        self.assertAlmostEqual(row["branch.delta_mse_change_zero_ablation_scaled"], -1.75)

    def test_tsa_reoptimizes_with_branch_zeroed_and_removes_hook(self):
        model = ResidualBranchForecaster().eval()
        attacker = TSAttacker(
            model, nn.MSELoss(), tau=1, epsilon=0.1, max_iter=1,
            candidate_batch_size=2, perturbation_mode="additive",
        )
        observer = TSFMObserver(model, ["branch"])
        x = torch.ones(1, 3, 1)
        y = torch.zeros(1, 1, 1)

        row = evaluate_patch_batch(
            model, attacker, observer, x, y, ["branch"],
            reoptimize_attack_under_zero_ablation=True,
        )[0]

        self.assertAlmostEqual(row["branch.adaptive_zero_clean_mse_scaled"], 1.0)
        self.assertAlmostEqual(
            row["branch.adaptive_zero_delta_mse_scaled"],
            row["branch.adaptive_zero_adv_mse_scaled"]
            - row["branch.adaptive_zero_clean_mse_scaled"],
        )
        self.assertEqual(row["branch.adaptive_zero_query_count"], 9)
        self.assertLessEqual(row["branch.adaptive_zero_changed_timesteps"], 1)
        self.assertEqual(len(row["branch.adaptive_zero_selected_time_indices"]), 1)
        self.assertTrue(torch.equal(model(x), 2 * x[:, :1]))

    def test_reverse_activation_patch_uses_same_sample_attacked_activation(self):
        model = TwoLayerModel().eval()
        attacker = FixedPerturbationAttacker()
        observer = TSFMObserver(model, ["encoder"])
        x = torch.ones(1, 3, 1)
        y = torch.zeros_like(x)

        row = evaluate_patch_batch(
            model,
            attacker,
            observer,
            x,
            y,
            ["encoder"],
            reverse_activation_patch_control=True,
        )[0]

        self.assertAlmostEqual(row["encoder.reverse_patched_mse_scaled"], 51.0)
        self.assertAlmostEqual(
            row["encoder.reverse_prediction_distance_to_clean_scaled"], 3.0
        )
        self.assertAlmostEqual(
            row["encoder.reverse_prediction_distance_to_adv_scaled"], 0.0
        )
        self.assertFalse(observer.hooks)

    def test_evaluator_patches_all_channels_of_channel_independent_sample(self):
        model = FlattenChannelForecaster(pred_len=3)
        attacker = FixedPerturbationAttacker()
        observer = TSFMObserver(model, ["branch"])
        x = torch.arange(2 * 7, dtype=torch.float32).reshape(1, 2, 7)
        y = torch.zeros(1, 3, 7)

        rows = evaluate_patch_batch(model, attacker, observer, x, y, ["branch"])

        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["branch.patched_mse_scaled"], rows[0]["clean_mse_scaled"])
        self.assertAlmostEqual(rows[0]["branch.patched_clean_forecast_mse_scaled"], 0.0)
        self.assertGreater(rows[0]["delta_mse_scaled"], 0.0)


class FakeMomentPipeline(nn.Module):
    loaded_model_id = None

    def __init__(self):
        super().__init__()
        self.marker = nn.Parameter(torch.tensor(0.0))

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.loaded_model_id = args[0]
        return cls()

    def init(self):
        return None


class FakeTimesFMModule(nn.Module):
    p = 4
    q = 10
    aridx = 5

    def __init__(self):
        super().__init__()
        self.marker = nn.Parameter(torch.tensor(0.0))
        self.device = torch.device("cpu")

    def decode(self, horizon, inputs, masks):
        self.last_inputs = inputs
        self.last_masks = masks
        output = torch.zeros(inputs.shape[0], inputs.shape[1] // self.p, 8, self.q)
        output[..., self.aridx] = inputs[:, -1, None, None]
        return output, torch.empty(0), None


class FakeTimesFMHub:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return types.SimpleNamespace(model=FakeTimesFMModule())


class CoreBehaviorTests(unittest.TestCase):
    def test_chunk_shuffle_is_deterministic_and_preserves_chunk_values(self):
        x = torch.arange(16, dtype=torch.float32).reshape(1, 8, 2)
        shuffled = chunk_shuffle_context(x, chunk_size=2, seed=17)
        repeated = chunk_shuffle_context(x, chunk_size=2, seed=17)

        self.assertTrue(torch.equal(shuffled, repeated))
        self.assertFalse(torch.equal(shuffled, x))
        original_chunks = sorted(tuple(x[0, i:i + 2].flatten().tolist()) for i in (0, 2, 4, 6))
        shuffled_chunks = sorted(tuple(shuffled[0, i:i + 2].flatten().tolist()) for i in (0, 2, 4, 6))
        self.assertEqual(original_chunks, shuffled_chunks)
        with self.assertRaisesRegex(ValueError, "divide"):
            chunk_shuffle_context(x, chunk_size=3, seed=17)

    def test_evaluator_uses_fixed_corruption_without_running_tsa(self):
        model = TwoLayerModel().eval()
        observer = TSFMObserver(model, ["encoder"])
        x = torch.tensor([[[1.0], [2.0], [3.0]]])
        corrupted = x.flip(dims=[1])
        rows = evaluate_patch_batch(
            model, FixedPerturbationAttacker(), observer, x, torch.zeros_like(x),
            ["encoder"], corrupted_input=corrupted, corruption_name="chunk_shuffle",
        )

        self.assertEqual(rows[0]["input_corruption"], "chunk_shuffle")
        self.assertEqual(rows[0]["query_count"], 0)
        self.assertEqual(rows[0]["selected_timesteps"], 0)
        self.assertEqual(rows[0]["selected_time_indices"], [])
        self.assertEqual(rows[0]["perturbation_changed_timesteps"], 2)

    def test_sparse_time_augmentation_changes_only_selected_time_steps(self):
        torch.manual_seed(7)
        original = torch.ones(3, 8, 4)
        augmented = _sparse_time_augmentation(original, tau=2, epsilon=0.1, probability=1.0)
        changed = (augmented != original).any(dim=2)

        self.assertTrue(torch.equal(changed.sum(dim=1), torch.tensor([2, 2, 2])))
        self.assertTrue(torch.all(augmented == augmented[:, :, :1]))
        self.assertTrue(torch.equal(
            _sparse_time_augmentation(original, 2, 0.1, 0.0), original
        ))

    def test_config_is_mapped_and_cli_can_override_it(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "experiment.json"
            config_path.write_text(
                '{"dataset":{"path":"data.csv","pred_len":96},'
                '"attack":{"max_iterations":7,"perturbation_mode":"additive",'
                '"support_policy":"random","support_seed":123},'
                '"evaluation":{"seed":42,"donor_activation_control":true,'
                '"reverse_activation_patch_control":true,'
                '"zero_activation_ablation":true,'
                '"reoptimize_attack_under_zero_ablation":true,'
                '"patch_interaction_pairs":[["a","b"]]}}',
                encoding="utf-8",
            )
            defaults = load_config_defaults(str(config_path))
            self.assertEqual(defaults["attack_max_iter"], 7)
            self.assertEqual(defaults["tsa_perturbation_mode"], "additive")
            self.assertEqual(defaults["support_policy"], "random")
            self.assertEqual(defaults["support_seed"], 123)
            self.assertTrue(defaults["donor_activation_control"])
            self.assertTrue(defaults["reverse_activation_patch_control"])
            self.assertTrue(defaults["zero_activation_ablation"])
            self.assertTrue(defaults["reoptimize_attack_under_zero_ablation"])
            self.assertEqual(defaults["patch_interaction_pairs"], [["a", "b"]])

            args = parse_args(["--config", str(config_path), "--pred_len", "48"])
            self.assertEqual(args.data_path, "data.csv")
            self.assertEqual(args.pred_len, 48)
            self.assertEqual(args.seed, 42)
            self.assertEqual(args.tsa_perturbation_mode, "additive")
            self.assertEqual(args.support_policy, "random")
            self.assertEqual(args.support_seed, 123)
            self.assertTrue(args.donor_activation_control)
            self.assertTrue(args.reverse_activation_patch_control)
            self.assertTrue(args.zero_activation_ablation)
            self.assertTrue(args.reoptimize_attack_under_zero_ablation)
            self.assertEqual(args.patch_interaction_pairs, [["a", "b"]])

            corruption_args = activation_patching_module.parse_args([
                "--input_corruption", "chunk_shuffle", "--chunk_size", "16"
            ])
            self.assertEqual(corruption_args.input_corruption, "chunk_shuffle")
            self.assertEqual(corruption_args.chunk_size, 16)

            overridden = parse_args([
                "--config", str(config_path), "--tsa_perturbation_mode", "relative"
            ])
            self.assertEqual(overridden.tsa_perturbation_mode, "relative")
            donor_disabled = parse_args([
                "--config", str(config_path), "--no-donor_activation_control"
            ])
            self.assertFalse(donor_disabled.donor_activation_control)
            reverse_disabled = parse_args([
                "--config", str(config_path), "--no-reverse_activation_patch_control"
            ])
            self.assertFalse(reverse_disabled.reverse_activation_patch_control)
            zero_ablation_disabled = parse_args([
                "--config", str(config_path), "--no-zero_activation_ablation"
            ])
            self.assertFalse(zero_ablation_disabled.zero_activation_ablation)
            cli_pairs = parse_args([
                "--patch_interaction_pairs", '[["cli_a","cli_b"]]'
            ])
            self.assertEqual(cli_pairs.patch_interaction_pairs, [["cli_a", "cli_b"]])

    def test_sparse_defense_config_is_complete(self):
        config = Path(__file__).resolve().parents[1] / "configs/etth1/moment_small_sparse_defense.json"
        args = parse_args(["--config", str(config)])

        self.assertEqual(args.mode, "train")
        self.assertEqual(args.model_id, "AutonLab/MOMENT-1-small")
        self.assertEqual(args.defense, "sparse_augmentation")
        self.assertEqual((args.defense_probability, args.defense_tau), (0.5, 9))

    def test_etth1_cross_model_configs_share_attack_protocol(self):
        config_dir = Path(__file__).resolve().parents[1] / "configs" / "etth1"
        parsed = [
            parse_args(["--config", str(config_dir / config_name)])
            for config_name in (
                "patchtst_tsa.json",
                "itransformer_tsa.json",
                "moment_tsa.json",
                "timer_tsa.json",
                "timesfm_tsa.json",
            )
        ]

        fixed_fields = (
            "dataset", "train_ratio", "val_ratio", "seq_len", "pred_len",
            "train_epochs", "train_batch_size", "learning_rate",
            "early_stopping_patience", "attack_method", "tau", "epsilon",
            "attack_max_iter", "tsa_candidate_batch_size", "batch_size",
            "max_batches", "seed", "target_layers",
        )
        reference = parsed[0]
        for args in parsed[1:]:
            for field in fixed_fields:
                self.assertEqual(getattr(args, field), getattr(reference, field), field)

    def test_dataset_respects_configured_split_ratios(self):
        data = [np.arange(100, dtype=np.float32).reshape(-1, 1)]
        train = TSDataset(data, seq_len=10, pred_len=5, flag="train", train_ratio=0.5, val_ratio=0.25)
        validation = TSDataset(data, seq_len=10, pred_len=5, flag="val", train_ratio=0.5, val_ratio=0.25)
        test = TSDataset(data, seq_len=10, pred_len=5, flag="test", train_ratio=0.5, val_ratio=0.25)

        self.assertEqual(len(train), 36)
        self.assertEqual(len(validation), 21)
        self.assertEqual(len(test), 21)

    def test_default_split_is_70_10_20(self):
        data = [np.arange(100, dtype=np.float32).reshape(-1, 1)]

        train = TSDataset(data, seq_len=10, pred_len=5, flag="train")
        validation = TSDataset(data, seq_len=10, pred_len=5, flag="val")
        test = TSDataset(data, seq_len=10, pred_len=5, flag="test")

        self.assertEqual(len(train), 56)
        self.assertEqual(len(validation), 6)
        self.assertEqual(len(test), 16)

    def test_experiment_outputs_are_machine_readable(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "run"
            args = types.SimpleNamespace(seed=2026, model_name="PatchTST")
            save_experiment_outputs(
                run_dir,
                args,
                {"final/clean_mse": 1.0},
                {"layer": {"mse": 1.0, "cos_dist": 0.1, "norm_ratio": 1.0, "l_inf": 2.0}},
            )

            self.assertTrue((run_dir / "config.json").is_file())
            self.assertTrue((run_dir / "metrics.json").is_file())
            self.assertIn("layer", (run_dir / "layer_metrics.csv").read_text(encoding="utf-8"))

    def test_tsa_selection_outputs_are_machine_readable(self):
        selections = SelectionAccumulator(seq_len=4)
        selections.update(torch.tensor([
            [True, False, True, False],
            [False, True, True, False],
        ]))

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "run"
            args = types.SimpleNamespace(seed=2026, model_name="PatchTST")
            save_experiment_outputs(
                run_dir, args, {}, {}, selection_summary=selections,
            )

            frequency = (run_dir / "selection_frequency.csv").read_text(encoding="utf-8")
            cooccurrence = (run_dir / "selection_cooccurrence.csv").read_text(encoding="utf-8")
            raw_indices = (run_dir / "selection_indices.jsonl").read_text(encoding="utf-8")

            self.assertIn("2,2,1.0", frequency)
            self.assertIn("0,2,1,0.5", cooccurrence)
            self.assertIn('"selected_indices": [0, 2]', raw_indices)

    def test_attack_subset_manifest_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir) / "run"
            args = types.SimpleNamespace(
                mode="attack", attack_max_samples=4, sample_manifest=None, seed=17
            )
            first = _sample_indices(20, args, run_dir)
            second = _sample_indices(20, args, run_dir)

            self.assertEqual(first, second)
            self.assertEqual(len(first), 4)
            self.assertTrue((run_dir / "sample_manifest.json").is_file())

    def test_progress_round_trip_restores_accumulators(self):
        signature = {"commit": "abc", "arguments": {"mode": "attack"}}
        selection = np.array([True, False, True])
        state = {
            "status": "running",
            "signature": signature,
            "processed_samples": 1,
            "clean_metrics": vars(MetricAccumulator(3.0, 2.0, 4)),
            "adv_metrics": vars(MetricAccumulator(4.0, 3.0, 4)),
            "selection_masks": [selection],
            "layer_values": {},
            "sample_records": [{"dataset_index": 7}],
            "training_summary": {"best_validation_mse": 0.5, "best_epoch": 2},
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "progress.pt"
            _save_progress(path, state)
            restored, clean, adv, selections = _restore_progress(path, signature, 3)

        self.assertEqual(restored["processed_samples"], 1)
        self.assertEqual(clean.sum_sq_err, 3.0)
        self.assertEqual(adv.sum_abs_err, 3.0)
        self.assertEqual(selections.counts.tolist(), [1, 0, 1])

    def test_scaler_uses_only_values_given_to_fit(self):
        scaler = StandardScaler()
        scaler.fit([np.array([[1.0], [3.0]])])
        self.assertAlmostEqual(float(scaler.mean[0]), 2.0)

    def test_observer_reports_cosine_distance(self):
        model = IdentityModel()
        observer = TSFMObserver(model, ["identity"])
        clean = torch.tensor([[[1.0, 2.0]]])

        same = observer.diagnose_divergence(clean, clean)
        opposite = observer.diagnose_divergence(clean, -clean)

        self.assertAlmostEqual(float(same["identity"]["cos_dist"][0]), 0.0, places=6)
        self.assertAlmostEqual(float(opposite["identity"]["cos_dist"][0]), 2.0, places=6)
        self.assertEqual(len(model.identity._forward_hooks), 0)

        captured = observer.capture_activations(clean)
        self.assertTrue(torch.equal(captured["identity"], clean))
        self.assertEqual(len(model.identity._forward_hooks), 0)

    def test_activation_patch_restores_clean_prediction_and_removes_hook(self):
        model = TwoLayerModel()
        observer = TSFMObserver(model, ["encoder"])
        clean = torch.tensor([[[1.0]]])
        attacked = torch.tensor([[[2.0]]])
        clean_activation = model.encoder(clean)

        clean_prediction = model(clean)
        patched_prediction = observer.forward_with_activation_patch(
            attacked, "encoder", clean_activation
        )
        unpatched_prediction = model(attacked)

        self.assertTrue(torch.equal(patched_prediction, clean_prediction))
        self.assertFalse(torch.equal(unpatched_prediction, clean_prediction))
        self.assertEqual(len(model.encoder._forward_hooks), 0)

    def test_activation_patch_rejects_shape_mismatch_and_cleans_up_hook(self):
        model = TwoLayerModel()
        observer = TSFMObserver(model, ["encoder"])

        with self.assertRaisesRegex(ValueError, "shape"):
            observer.forward_with_activation_patch(
                torch.ones(1, 1, 1), "encoder", torch.ones(1, 2, 1)
            )

        self.assertEqual(len(model.encoder._forward_hooks), 0)

    def test_activation_patch_preserves_tuple_layer_outputs(self):
        model = TupleLayerModel()
        observer = TSFMObserver(model, ["encoder"])
        clean = torch.ones(1, 2, 1)
        attacked = torch.full_like(clean, 2.0)

        patched = observer.forward_with_activation_patch(attacked, "encoder", clean)

        self.assertTrue(torch.equal(patched, clean))

    def test_layer_metrics_are_weighted_across_all_instances(self):
        accumulator = LayerMetricAccumulator()
        accumulator.update({"layer": {"mse": np.array([1.0, 3.0])}})
        accumulator.update({"layer": {"mse": np.array([8.0])}})

        self.assertAlmostEqual(accumulator.means()["layer"]["mse"], 4.0)

    def test_moment_checkpoint_is_loaded(self):
        fake_module = types.ModuleType("momentfm")
        fake_module.MOMENTPipeline = FakeMomentPipeline

        with tempfile.TemporaryDirectory() as tmp_dir:
            checkpoint = Path(tmp_dir) / "moment.pt"
            torch.save({"marker": torch.tensor(7.0)}, checkpoint)
            with patch.dict(sys.modules, {"momentfm": fake_module}):
                wrapper = MOMENTWrapper(
                    seq_len=8,
                    pred_len=2,
                    c_in=1,
                    checkpoint_path=str(checkpoint),
                )

        self.assertAlmostEqual(float(wrapper.model.marker), 7.0)

    def test_moment_model_id_can_select_small_variant(self):
        fake_module = types.ModuleType("momentfm")
        fake_module.MOMENTPipeline = FakeMomentPipeline
        with patch.dict(sys.modules, {"momentfm": fake_module}):
            load_tsfm_wrapper("MOMENT", 8, 2, 1, model_id="AutonLab/MOMENT-1-small")

        self.assertEqual(FakeMomentPipeline.loaded_model_id, "AutonLab/MOMENT-1-small")

    def test_timer_matches_unified_shape_and_is_trainable(self):
        wrapper = TimerWrapper(
            seq_len=8,
            pred_len=4,
            c_in=2,
            patch_len=4,
            d_model=8,
            n_heads=2,
            e_layers=1,
            d_ff=16,
            dropout=0.0,
        )
        output = wrapper(torch.randn(3, 8, 2))

        self.assertEqual(tuple(output.shape), (3, 4, 2))
        self.assertEqual(wrapper.training_strategy, "full")
        self.assertTrue(wrapper.is_channel_independent)

    def test_timesfm_uses_official_decoder_and_restores_channels(self):
        fake_module = types.ModuleType("timesfm")
        fake_module.TimesFM_2p5_200M_torch = FakeTimesFMHub
        with patch.dict(sys.modules, {"timesfm": fake_module}):
            wrapper = TimesFMWrapper(seq_len=6, pred_len=3, c_in=2)
            output = wrapper(torch.arange(24, dtype=torch.float32).reshape(2, 6, 2))

        self.assertEqual(tuple(output.shape), (2, 3, 2))
        self.assertEqual(wrapper.training_strategy, "zero_shot")
        self.assertTrue(wrapper.is_channel_independent)
        self.assertFalse(wrapper.supports_input_gradients)
        self.assertEqual(tuple(wrapper.model.last_inputs.shape), (4, 8))
        self.assertTrue(wrapper.model.last_masks[:, :2].all())


if __name__ == "__main__":
    unittest.main()
