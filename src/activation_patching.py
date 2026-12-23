"""Small, reproducible evaluator for layer-wise activation patching.

This is an analysis runner, not a defense: clean activations are transplanted
into an adversarial forward pass to measure conditional patch effects. These
effects do not by themselves identify pure mediation or an information path.
"""

from __future__ import annotations

import argparse
import csv
from bisect import bisect_left, bisect_right
from collections import defaultdict
import hashlib
import json
import platform
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Iterable

import numpy as np
import torch
from torch import Tensor, nn

try:
    from attacker import FixedSupportAttacker, TSAttacker, TSFMObserver
    from data import get_dataloader_and_scaler
    from main import _resolve_target_layers, build_arg_parser, load_config_defaults, set_seed
    from model import load_tsfm_wrapper
except ImportError:  # Support both ``python src/activation_patching.py`` and imports.
    from .attacker import FixedSupportAttacker, TSAttacker, TSFMObserver
    from .data import get_dataloader_and_scaler
    from .main import _resolve_target_layers, build_arg_parser, load_config_defaults, set_seed
    from .model import load_tsfm_wrapper


def parse_args(argv=None):
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=str, default=None)
    config_args, _ = config_parser.parse_known_args(argv)

    parser = build_arg_parser()
    parser.add_argument(
        "--tsa_epsilon_reference",
        choices=["shared_scaler_std", "series_train_std"],
        default="shared_scaler_std",
        help="Reference scale for additive TSA epsilon; series_train_std is activation-patching only.",
    )
    parser.add_argument(
        "--input_corruption",
        choices=["tsa_sparse", "chunk_shuffle"],
        default="tsa_sparse",
        help="Use sparse TSA or a non-optimized temporal chunk-shuffle reference.",
    )
    parser.add_argument(
        "--attack_objective",
        choices=["clean_forecast_divergence", "target_mse_increase"],
        default="clean_forecast_divergence",
        help="TSA maximizes distance from the clean forecast (default) or MSE to ground truth.",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=16,
        help="Chunk length for the chunk_shuffle input corruption.",
    )
    if config_args.config:
        parser.set_defaults(**load_config_defaults(config_args.config))
    return parser.parse_args(argv)


def chunk_shuffle_context(x: Tensor, chunk_size: int, seed: int) -> Tensor:
    """Permute non-overlapping temporal chunks while preserving their values."""
    if x.ndim != 3:
        raise ValueError("Expected input with shape (batch, time, channels)")
    if chunk_size <= 0 or x.shape[1] % chunk_size:
        raise ValueError("chunk_size must be positive and divide the context length")
    chunk_count = x.shape[1] // chunk_size
    if chunk_count < 2:
        raise ValueError("chunk_shuffle requires at least two temporal chunks")
    rng = np.random.default_rng(seed)
    order = rng.permutation(chunk_count)
    while np.array_equal(order, np.arange(chunk_count)):
        order = rng.permutation(chunk_count)
    chunks = x.reshape(x.shape[0], chunk_count, chunk_size, x.shape[2])
    return chunks[:, order].reshape_as(x)


def series_train_std_epsilon(
    scaled_series: np.ndarray,
    train_ratio: float,
    epsilon_fraction: float,
    shared_scaler_std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Convert a per-series train-prefix raw-std budget to model-input units."""
    values = np.asarray(scaled_series)
    scaler_std = np.asarray(shared_scaler_std)
    if values.ndim != 2 or scaler_std.ndim != 1 or values.shape[1] != scaler_std.size:
        raise ValueError("Expected a (time, features) series and one shared scaler std per feature")
    if not np.isfinite(train_ratio) or not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be finite and strictly between zero and one")
    if not np.isfinite(epsilon_fraction) or epsilon_fraction < 0:
        raise ValueError("epsilon_fraction must be finite and non-negative")
    if not np.isfinite(scaler_std).all() or (scaler_std <= 0).any():
        raise ValueError("shared scaler std must be finite and positive")
    train_length = int(len(values) * train_ratio)
    if train_length <= 0:
        raise ValueError("Series has no training-prefix samples for epsilon calibration")
    train_std_scaled = values[:train_length].std(axis=0)
    if not np.isfinite(train_std_scaled).all():
        raise ValueError("Series training-prefix std contains non-finite values")
    train_std_raw = train_std_scaled * scaler_std
    return (
        epsilon_fraction * train_std_scaled,
        epsilon_fraction * train_std_raw,
        train_std_raw,
        train_length,
    )


def spaced_test_indices(dataset, limit: int, window: int) -> list[int]:
    """Choose deterministic non-overlapping input+forecast windows by series."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    if window <= 0:
        raise ValueError("window must be positive")

    selected = []
    last_start_by_series = {}
    for dataset_index, (series_id, start) in enumerate(dataset.valid_indices):
        previous = last_start_by_series.get(series_id)
        if previous is None or start - previous >= window:
            selected.append(dataset_index)
            last_start_by_series[series_id] = start

    if len(selected) <= limit:
        return selected
    positions = np.linspace(0, len(selected) - 1, num=limit, dtype=int)
    return [selected[position] for position in positions]


def load_or_create_manifest(
    dataset, limit: int, window: int, path: Path, context: dict[str, object] | None = None
) -> list[int]:
    """Reuse a paired-sample manifest, or persist a deterministic one once."""
    path = Path(path)
    if path.exists():
        content = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(content, dict) or "indices" not in content:
            raise ValueError(f"Invalid sample manifest: {path}")
        if content.get("dataset_size") != len(dataset):
            raise ValueError("Sample manifest dataset_size does not match the current test split")
        for key, expected in (context or {}).items():
            if content.get(key) != expected:
                raise ValueError(f"Sample manifest {key} does not match the current run")
        indices = content["indices"]
        if (
            not isinstance(indices, list)
            or not indices
            or len(indices) > limit
            or len(indices) != len(set(indices))
            or any(type(index) is not int or index < 0 or index >= len(dataset) for index in indices)
        ):
            raise ValueError("Sample manifest indices are empty, invalid, duplicated, or exceed the requested limit")
        starts_by_series = {}
        for index in indices:
            series_id, start = dataset.valid_indices[index]
            starts_by_series.setdefault(series_id, []).append(start)
        for starts in starts_by_series.values():
            starts.sort()
            if any(current - previous < window for previous, current in zip(starts, starts[1:])):
                raise ValueError("Sample manifest contains overlapping windows within a series")
        return indices

    indices = spaced_test_indices(dataset, limit, window)
    if not indices:
        raise ValueError("No eligible test windows found")
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"dataset_size": len(dataset), **(context or {}), "indices": indices}
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return indices


def nearest_nonoverlapping_same_series_donors(
    dataset, indices: list[int], window: int
) -> dict[int, int]:
    """Use the nearest unselected, non-overlapping window from the same series."""
    if window <= 0:
        raise ValueError("window must be positive")
    evaluated = set(indices)
    grouped = defaultdict(list)
    for index, (series_id, start) in enumerate(dataset.valid_indices):
        grouped[series_id].append((start, index))

    by_series = {
        series_id: (
            [start for start, _ in samples],
            [index for _, index in samples],
        )
        for series_id, samples in grouped.items()
    }
    donors = {}
    for index in indices:
        series_id, start = dataset.valid_indices[index]
        starts, sample_indices = by_series[series_id]
        left = bisect_right(starts, start - window) - 1
        while left >= 0 and sample_indices[left] in evaluated:
            left -= 1
        right = bisect_left(starts, start + window)
        while right < len(starts) and sample_indices[right] in evaluated:
            right += 1
        candidates = [position for position in (left, right) if 0 <= position < len(starts)]
        if not candidates:
            raise ValueError(
                "Donor activation control requires an unselected, non-overlapping window "
                f"in series {series_id} for dataset index {index}."
            )
        donor_position = min(
            candidates,
            key=lambda position: (abs(starts[position] - start), starts[position] < start),
        )
        donors[index] = sample_indices[donor_position]
    return donors


def ensure_output_available(run_dir: Path) -> None:
    """Refuse to replace completed artifacts from a previous run."""
    run_dir = Path(run_dir)
    existing = [
        name for name in ("activation_patching.csv", "summary.json", "metadata.json")
        if (run_dir / name).exists()
    ]
    if existing:
        raise FileExistsError(
            f"Refusing to overwrite existing activation-patching output(s) in {run_dir}: "
            f"{', '.join(existing)}. Choose a new --experiment_name."
        )


def summarize_rows(rows: list[dict[str, object]], layer_names: Iterable[str]) -> dict[str, object]:
    """Aggregate paired per-sample metrics without discarding row-level values."""
    metric_names = (
        "clean_mse_scaled", "adv_mse_scaled", "delta_mse_scaled", "query_count",
        "perturbation_changed_timesteps", "perturbation_changed_elements",
        "perturbation_scaled_linf", "perturbation_scaled_l2",
        "perturbation_raw_linf", "perturbation_raw_l2",
        "epsilon_scaled_linf_cap", "epsilon_raw_linf_cap",
    )

    def mean_for(name: str):
        values = [float(row[name]) for row in rows if row.get(name) is not None]
        return float(np.mean(values)) if values else None

    summary: dict[str, object] = {
        "samples": len(rows),
        "mean_metrics": {name: mean_for(name) for name in metric_names},
        "layers": {},
    }
    layer_summary = summary["layers"]
    for layer in layer_names:
        layer_summary[layer] = {
            metric: mean_for(f"{layer}.{metric}")
            for metric in (
                "patched_mse_scaled",
                "sham_patched_mse_scaled",
                "sham_prediction_distance_scaled",
                "recovery_mse_scaled",
                "recovery_fraction",
                "patched_clean_forecast_mse_scaled",
                "reverse_patched_mse_scaled",
                "reverse_prediction_distance_to_clean_scaled",
                "reverse_prediction_distance_to_adv_scaled",
                "donor_patched_mse_scaled",
                "donor_prediction_distance_scaled",
                "donor_recovery_mse_scaled",
                "donor_patched_clean_forecast_mse_scaled",
                "donor_clean_forecast_distance_scaled",
                "donor_patch_source_forecast_distance_scaled",
                "donor_activation_relative_l2",
                "donor_activation_cosine_similarity",
                "clean_vs_donor_recovery_contrast_scaled",
                "clean_vs_donor_distance_benefit_scaled",
                "clean_mse_zero_ablation_scaled",
                "adv_mse_zero_ablation_scaled",
                "delta_mse_zero_ablation_scaled",
                "clean_cost_zero_ablation_scaled",
                "delta_mse_change_zero_ablation_scaled",
                "adaptive_zero_clean_mse_scaled",
                "adaptive_zero_adv_mse_scaled",
                "adaptive_zero_delta_mse_scaled",
                "adaptive_zero_delta_change_vs_intact_scaled",
                "adaptive_zero_forecast_distance_scaled",
                "adaptive_zero_query_count",
                "adaptive_zero_changed_timesteps",
                "adaptive_zero_scaled_linf",
                "adaptive_zero_raw_linf",
            )
        }
    interaction_names = sorted({
        key.rsplit(".", 1)[0]
        for row in rows
        for key in row
        if key.endswith(".factorial_interaction_mse_scaled")
    })
    summary["patch_interactions"] = {
        name: {
            metric: mean_for(f"{name}.{metric}")
            for metric in (
                "joint_patched_mse_scaled",
                "joint_sham_mse_scaled",
                "joint_sham_prediction_distance_scaled",
                "factorial_interaction_mse_scaled",
                "candidate_clean_control_attacked_mse_scaled",
                "candidate_clean_control_attacked_recovery_mse_scaled",
                "candidate_clean_control_attacked_clean_forecast_distance_scaled",
                "downstream_control_recompute_benefit_mse_scaled",
                "downstream_control_recompute_clean_distance_change_scaled",
            )
        }
        for name in interaction_names
    }
    return summary


def resolve_patch_interaction_pairs(
    model: nn.Module,
    pairs: list[tuple[str, str]] | list[list[str]] | None,
    layer_names: Iterable[str],
) -> list[tuple[str, str]]:
    """Resolve ordered candidate/control pairs and ensure both are captured."""
    captured = set(layer_names)
    resolved_pairs = []
    for pair in pairs or []:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"Each patch interaction pair must contain two layer names: {pair}")
        resolved = []
        for requested in pair:
            if not isinstance(requested, str) or not requested:
                raise ValueError(f"Invalid layer name in patch interaction pair: {pair}")
            matches = _resolve_target_layers(model, requested)
            if len(matches) != 1:
                raise ValueError(f"Expected one layer match for {requested!r}, got {matches}")
            resolved.append(matches[0])
        layer_a, layer_b = resolved
        if layer_a == layer_b:
            raise ValueError(f"Patch interaction pair must contain distinct layers: {pair}")
        missing = [name for name in resolved if name not in captured]
        if missing:
            raise ValueError(
                f"Patch interaction layers must also be in target_layers; missing: {missing}"
            )
        resolved_pairs.append((layer_a, layer_b))
    return resolved_pairs


@torch.no_grad()
def evaluate_patch_batch(
    model: nn.Module,
    attacker: TSAttacker,
    observer: TSFMObserver,
    x: Tensor,
    y: Tensor,
    layer_names: Iterable[str],
    scaler=None,
    series_ids: list[int] | None = None,
    sample_indices: list[int] | None = None,
    donor_activations: list[dict[str, Tensor]] | None = None,
    donor_clean_predictions: list[Tensor] | None = None,
    donor_indices: list[int] | None = None,
    reverse_activation_patch_control: bool = False,
    zero_activation_ablation: bool = False,
    reoptimize_attack_under_zero_ablation: bool = False,
    patch_interaction_pairs: list[tuple[str, str]] | None = None,
    corrupted_input: Tensor | None = None,
    corruption_name: str = "tsa_sparse",
    attack_objective: str = "clean_forecast_divergence",
) -> list[dict[str, object]]:
    """Evaluate clean, corrupted, and per-layer patched forecasts on one batch."""
    layers = list(layer_names)
    if attack_objective not in {"clean_forecast_divergence", "target_mse_increase"}:
        raise ValueError(f"Unsupported attack objective: {attack_objective}")
    if not layers:
        raise ValueError("At least one layer is required")
    if donor_activations is not None and len(donor_activations) != x.shape[0]:
        raise ValueError("donor_activations must contain one activation map per sample")
    if donor_clean_predictions is not None and len(donor_clean_predictions) != x.shape[0]:
        raise ValueError("donor_clean_predictions must contain one prediction per sample")
    if donor_activations is not None and donor_clean_predictions is None:
        raise ValueError("donor_clean_predictions are required when donor activations are patched")
    if donor_indices is not None and len(donor_indices) != x.shape[0]:
        raise ValueError("donor_indices must contain one index per sample")
    interaction_pairs = list(patch_interaction_pairs or [])
    for pair in interaction_pairs:
        if (
            not isinstance(pair, (tuple, list))
            or len(pair) != 2
            or pair[0] == pair[1]
            or any(name not in layers for name in pair)
        ):
            raise ValueError(f"Invalid patch interaction pair: {pair}")

    model.eval()
    clean_pred = model(x)
    if not torch.isfinite(clean_pred).all():
        raise ValueError("Clean prediction contains non-finite values")
    clean_activations = observer.capture_activations(x)
    missing = [name for name in layers if name not in clean_activations]
    if missing:
        raise ValueError(f"No clean activation captured for layer(s): {missing}")

    if corrupted_input is None:
        # TSA differentiates through its model; enable gradients only for attack search.
        with torch.enable_grad():
            attack_target = (
                clean_pred.detach()
                if attack_objective == "clean_forecast_divergence"
                else y
            )
            if isinstance(attacker, FixedSupportAttacker):
                weights = attacker.attack(
                    x, attack_target, sample_indices=sample_indices
                )
            else:
                weights = attacker.attack(x, attack_target)
        x_adv = attacker.apply_perturbation(x, weights)
    else:
        if corrupted_input.shape != x.shape or corrupted_input.device != x.device:
            raise ValueError("corrupted_input must match input shape and device")
        if corrupted_input.dtype != x.dtype or not torch.isfinite(corrupted_input).all():
            raise ValueError("corrupted_input must be finite and match input dtype")
        if reoptimize_attack_under_zero_ablation:
            raise ValueError("Attack re-optimization is not defined for fixed input corruptions")
        x_adv = corrupted_input
    adv_pred = model(x_adv)
    if not torch.isfinite(x_adv).all() or not torch.isfinite(adv_pred).all():
        raise ValueError("Input corruption produced non-finite inputs or predictions")
    perturbation = x_adv - x
    epsilon_for_features = getattr(attacker, "_epsilon_for_features", None)
    epsilon = (
        epsilon_for_features(x)
        if corrupted_input is None and callable(epsilon_for_features) else None
    )
    if epsilon is not None and epsilon.ndim == 1 and attacker.perturbation_mode == "additive":
        actual_scaled_by_feature = perturbation.abs().amax(dim=(0, 1))
        roundoff = torch.finfo(x.dtype).eps * torch.maximum(x.abs(), x_adv.abs()).amax(dim=(0, 1)) * 2
        tolerance = epsilon.abs() * 1e-5 + roundoff
        if (actual_scaled_by_feature > epsilon + tolerance).any():
            raise ValueError("TSA exceeded the configured per-feature model-input epsilon")
    changed = perturbation.ne(0)
    query_counts = getattr(attacker, "last_query_counts", None)

    def per_sample_mse(prediction: Tensor) -> Tensor:
        return (prediction - y).pow(2).flatten(start_dim=1).mean(dim=1)

    clean_mse = per_sample_mse(clean_pred)
    adv_mse = per_sample_mse(adv_pred)
    adversarial_activations = observer.capture_activations(x_adv)

    def aligned_activation(activations: dict[str, Tensor], layer: str, sample: int) -> Tensor:
        activation = activations[layer]
        if activation.shape[0] == x.shape[0]:
            return activation[sample : sample + 1]
        if activation.shape[0] == x.shape[0] * x.shape[2]:
            first_channel = sample * x.shape[2]
            return activation[first_channel : first_channel + x.shape[2]]
        raise ValueError(
            f"Cannot align activation for {layer}: leading dimension {activation.shape[0]} "
            f"does not match batch {x.shape[0]} or batch×channels {x.shape[0] * x.shape[2]}"
        )

    rows = []
    for sample in range(x.shape[0]):
        row: dict[str, object] = {
            "sample_in_batch": sample,
            "clean_mse_scaled": float(clean_mse[sample].item()),
            "adv_mse_scaled": float(adv_mse[sample].item()),
            "delta_mse_scaled": float((adv_mse[sample] - clean_mse[sample]).item()),
            "input_corruption": corruption_name,
            "attack_objective": attack_objective if corrupted_input is None else None,
            "selected_timesteps": int(
                attacker.last_selected_mask[sample].sum().item()
                if corrupted_input is None and attacker.last_selected_mask is not None else 0
            ),
            "selected_time_indices": (
                torch.where(attacker.last_selected_mask[sample])[0].tolist()
                if corrupted_input is None and attacker.last_selected_mask is not None else []
            ),
            "query_count": (
                int(query_counts[sample].item())
                if corrupted_input is None and query_counts is not None else 0
            ),
            "perturbation_changed_timesteps": int(changed[sample].any(dim=-1).sum().item()),
            "perturbation_changed_elements": int(changed[sample].sum().item()),
            "perturbation_scaled_linf": float(perturbation[sample].abs().amax().item()),
            "perturbation_scaled_l2": float(perturbation[sample].flatten().norm(p=2).item()),
        }
        if scaler is not None:
            series_id = series_ids[sample] if series_ids is not None else None
            sample_scaler = (
                scaler.for_series([series_id])
                if series_id is not None and hasattr(scaler, "for_series")
                else scaler
            )
            raw_std = torch.as_tensor(
                sample_scaler.std, device=x.device, dtype=x.dtype
            )
            raw_delta = perturbation[sample : sample + 1] * raw_std
            if epsilon is not None and epsilon.ndim == 1 and attacker.perturbation_mode == "additive":
                raw_budget = epsilon * raw_std.reshape(-1)
                actual_raw_by_feature = raw_delta.abs().amax(dim=(0, 1))
                tolerance = raw_budget.abs() * 1e-5 + roundoff * raw_std.reshape(-1)
                if (actual_raw_by_feature > raw_budget + tolerance).any():
                    raise ValueError("TSA exceeded the configured per-feature raw epsilon")
            row["perturbation_raw_linf"] = float(raw_delta.abs().amax().item())
            row["perturbation_raw_l2"] = float(raw_delta.flatten().norm(p=2).item())
        denominator = adv_mse[sample] - clean_mse[sample]
        for layer in layers:
            replacement = aligned_activation(clean_activations, layer, sample)
            sham_replacement = aligned_activation(adversarial_activations, layer, sample)
            sham_pred = observer.forward_with_activation_patch(
                x_adv[sample : sample + 1], layer, sham_replacement
            )
            sham_mse = per_sample_mse(sham_pred)[0]
            sham_prediction_distance = (
                sham_pred - adv_pred[sample : sample + 1]
            ).pow(2).mean()
            if not torch.isfinite(sham_mse) or not torch.isfinite(sham_prediction_distance):
                raise ValueError(f"Sham patch for {layer} produced non-finite metrics")
            patched_pred = observer.forward_with_activation_patch(
                x_adv[sample : sample + 1],
                layer,
                replacement,
            )
            patched_mse = per_sample_mse(patched_pred)[0]
            if not torch.isfinite(patched_mse):
                raise ValueError(f"Patched prediction for {layer} has non-finite MSE")
            recovery = adv_mse[sample] - patched_mse
            clean_forecast_distance = (
                patched_pred - clean_pred[sample : sample + 1]
            ).pow(2).mean()
            if not torch.isfinite(clean_forecast_distance):
                raise ValueError(f"Patched forecast distance for {layer} is non-finite")
            row[f"{layer}.patched_mse_scaled"] = float(patched_mse.item())
            row[f"{layer}.sham_patched_mse_scaled"] = float(sham_mse.item())
            row[f"{layer}.sham_prediction_distance_scaled"] = float(
                sham_prediction_distance.item()
            )
            row[f"{layer}.recovery_mse_scaled"] = float(recovery.item())
            row[f"{layer}.patched_clean_forecast_mse_scaled"] = float(
                clean_forecast_distance.item()
            )
            row[f"{layer}.recovery_fraction"] = (
                float((recovery / denominator).item())
                if abs(float(denominator.item())) > 1e-12 else None
            )
            if zero_activation_ablation:
                zero_replacement = torch.zeros_like(replacement)
                clean_zero_pred = observer.forward_with_activation_patch(
                    x[sample : sample + 1], layer, zero_replacement
                )
                adv_zero_pred = observer.forward_with_activation_patch(
                    x_adv[sample : sample + 1], layer, zero_replacement
                )
                clean_zero_mse = per_sample_mse(clean_zero_pred)[0]
                adv_zero_mse = per_sample_mse(adv_zero_pred)[0]
                zero_delta = adv_zero_mse - clean_zero_mse
                if not all(torch.isfinite(value) for value in (
                    clean_zero_mse, adv_zero_mse, zero_delta,
                )):
                    raise ValueError(f"Zero ablation for {layer} produced non-finite metrics")
                row[f"{layer}.clean_mse_zero_ablation_scaled"] = float(
                    clean_zero_mse.item()
                )
                row[f"{layer}.adv_mse_zero_ablation_scaled"] = float(
                    adv_zero_mse.item()
                )
                row[f"{layer}.delta_mse_zero_ablation_scaled"] = float(
                    zero_delta.item()
                )
                row[f"{layer}.clean_cost_zero_ablation_scaled"] = float(
                    (clean_zero_mse - clean_mse[sample]).item()
                )
                row[f"{layer}.delta_mse_change_zero_ablation_scaled"] = float(
                    (zero_delta - denominator).item()
                )
            if reverse_activation_patch_control:
                reverse_pred = observer.forward_with_activation_patch(
                    x[sample : sample + 1], layer, sham_replacement
                )
                reverse_mse = per_sample_mse(reverse_pred)[0]
                reverse_clean_distance = (
                    reverse_pred - clean_pred[sample : sample + 1]
                ).pow(2).mean()
                reverse_adv_distance = (
                    reverse_pred - adv_pred[sample : sample + 1]
                ).pow(2).mean()
                if not all(torch.isfinite(value) for value in (
                    reverse_mse, reverse_clean_distance, reverse_adv_distance,
                )):
                    raise ValueError(f"Reverse patch for {layer} produced non-finite metrics")
                row[f"{layer}.reverse_patched_mse_scaled"] = float(reverse_mse.item())
                row[f"{layer}.reverse_prediction_distance_to_clean_scaled"] = float(
                    reverse_clean_distance.item()
                )
                row[f"{layer}.reverse_prediction_distance_to_adv_scaled"] = float(
                    reverse_adv_distance.item()
                )
            if donor_activations is not None:
                if layer not in donor_activations[sample]:
                    raise ValueError(f"No donor activation captured for layer {layer}")
                donor_replacement = donor_activations[sample][layer].to(
                    device=replacement.device, dtype=replacement.dtype
                )
                matched_flat = replacement.flatten(start_dim=1)
                donor_flat = donor_replacement.flatten(start_dim=1)
                donor_activation_relative_l2 = (
                    (donor_flat - matched_flat).norm(p=2)
                    / matched_flat.norm(p=2).clamp_min(1e-12)
                )
                donor_activation_cosine = torch.nn.functional.cosine_similarity(
                    matched_flat, donor_flat, dim=1
                ).mean()
                donor_pred = observer.forward_with_activation_patch(
                    x_adv[sample : sample + 1], layer, donor_replacement
                )
                donor_clean_pred = donor_clean_predictions[sample].to(
                    device=clean_pred.device, dtype=clean_pred.dtype
                )
                donor_mse = per_sample_mse(donor_pred)[0]
                donor_prediction_distance = (
                    donor_pred - adv_pred[sample : sample + 1]
                ).pow(2).mean()
                donor_clean_forecast_distance = (
                    donor_pred - clean_pred[sample : sample + 1]
                ).pow(2).mean()
                donor_source_forecast_distance = (
                    donor_clean_pred - clean_pred[sample : sample + 1]
                ).pow(2).mean()
                donor_patch_source_forecast_distance = (
                    donor_pred - donor_clean_pred
                ).pow(2).mean()
                if not all(torch.isfinite(value) for value in (
                    donor_mse, donor_prediction_distance, donor_clean_forecast_distance,
                    donor_source_forecast_distance, donor_patch_source_forecast_distance,
                    donor_activation_relative_l2, donor_activation_cosine,
                )):
                    raise ValueError(f"Donor patch for {layer} produced non-finite metrics")
                donor_recovery = adv_mse[sample] - donor_mse
                row[f"{layer}.donor_patched_mse_scaled"] = float(donor_mse.item())
                row[f"{layer}.donor_prediction_distance_scaled"] = float(
                    donor_prediction_distance.item()
                )
                row[f"{layer}.donor_recovery_mse_scaled"] = float(donor_recovery.item())
                row[f"{layer}.donor_patched_clean_forecast_mse_scaled"] = float(
                    donor_clean_forecast_distance.item()
                )
                row[f"{layer}.donor_clean_forecast_distance_scaled"] = float(
                    donor_source_forecast_distance.item()
                )
                row[f"{layer}.donor_patch_source_forecast_distance_scaled"] = float(
                    donor_patch_source_forecast_distance.item()
                )
                row[f"{layer}.donor_activation_relative_l2"] = float(
                    donor_activation_relative_l2.item()
                )
                row[f"{layer}.donor_activation_cosine_similarity"] = float(
                    donor_activation_cosine.item()
                )
                row[f"{layer}.clean_vs_donor_recovery_contrast_scaled"] = float(
                    (recovery - donor_recovery).item()
                )
                row[f"{layer}.clean_vs_donor_distance_benefit_scaled"] = float(
                    (donor_clean_forecast_distance - clean_forecast_distance).item()
                )
                if donor_indices is not None:
                    row[f"{layer}.donor_dataset_index"] = donor_indices[sample]
            if reoptimize_attack_under_zero_ablation:
                with observer.zero_activation(layer):
                    zero_clean_pred = model(x[sample : sample + 1])
                    with torch.enable_grad():
                        zero_attack_target = (
                            zero_clean_pred.detach()
                            if attack_objective == "clean_forecast_divergence"
                            else y[sample : sample + 1]
                        )
                        if isinstance(attacker, FixedSupportAttacker):
                            zero_weights = attacker.attack(
                                x[sample : sample + 1],
                                zero_attack_target,
                                sample_indices=(
                                    [sample_indices[sample]]
                                    if sample_indices is not None else None
                                ),
                            )
                        else:
                            zero_weights = attacker.attack(
                                x[sample : sample + 1], zero_attack_target
                            )
                    zero_adv_x = attacker.apply_perturbation(
                        x[sample : sample + 1], zero_weights
                    )
                    zero_adv_pred = model(zero_adv_x)
                zero_clean_mse = per_sample_mse(zero_clean_pred)[0]
                zero_adv_mse = per_sample_mse(zero_adv_pred)[0]
                zero_perturbation = zero_adv_x - x[sample : sample + 1]
                zero_mask = zero_perturbation.ne(0)
                zero_selected_mask = attacker.last_selected_mask
                row[f"{layer}.adaptive_zero_clean_mse_scaled"] = float(
                    zero_clean_mse.item()
                )
                row[f"{layer}.adaptive_zero_adv_mse_scaled"] = float(
                    zero_adv_mse.item()
                )
                row[f"{layer}.adaptive_zero_delta_mse_scaled"] = float(
                    (zero_adv_mse - zero_clean_mse).item()
                )
                row[f"{layer}.adaptive_zero_delta_change_vs_intact_scaled"] = float(
                    (zero_adv_mse - zero_clean_mse - denominator).item()
                )
                row[f"{layer}.adaptive_zero_forecast_distance_scaled"] = float(
                    (zero_adv_pred - zero_clean_pred).pow(2).mean().item()
                )
                row[f"{layer}.adaptive_zero_query_count"] = (
                    int(attacker.last_query_counts[0].item())
                    if attacker.last_query_counts is not None else None
                )
                row[f"{layer}.adaptive_zero_selected_time_indices"] = (
                    torch.where(zero_selected_mask[0])[0].tolist()
                    if zero_selected_mask is not None else []
                )
                row[f"{layer}.adaptive_zero_changed_timesteps"] = int(
                    zero_mask.any(dim=-1).sum().item()
                )
                row[f"{layer}.adaptive_zero_scaled_linf"] = float(
                    zero_perturbation.abs().amax().item()
                )
                if scaler is not None:
                    series_id = series_ids[sample] if series_ids is not None else None
                    sample_scaler = (
                        scaler.for_series([series_id])
                        if series_id is not None and hasattr(scaler, "for_series")
                        else scaler
                    )
                    zero_raw_delta = sample_scaler.inverse_transform(zero_adv_x) - (
                        sample_scaler.inverse_transform(x[sample : sample + 1])
                    )
                    row[f"{layer}.adaptive_zero_raw_linf"] = float(
                        zero_raw_delta.abs().amax().item()
                    )
        for layer_a, layer_b in interaction_pairs:
            clean_a = aligned_activation(clean_activations, layer_a, sample)
            clean_b = aligned_activation(clean_activations, layer_b, sample)
            adv_a = aligned_activation(adversarial_activations, layer_a, sample)
            adv_b = aligned_activation(adversarial_activations, layer_b, sample)
            candidate_clean_control_attacked_pred = observer.forward_with_activation_patches(
                x_adv[sample : sample + 1], {layer_a: clean_a, layer_b: adv_b}
            )
            joint_pred = observer.forward_with_activation_patches(
                x_adv[sample : sample + 1], {layer_a: clean_a, layer_b: clean_b}
            )
            joint_sham_pred = observer.forward_with_activation_patches(
                x_adv[sample : sample + 1], {layer_a: adv_a, layer_b: adv_b}
            )
            joint_mse = per_sample_mse(joint_pred)[0]
            joint_sham_mse = per_sample_mse(joint_sham_pred)[0]
            joint_sham_distance = (
                joint_sham_pred - adv_pred[sample : sample + 1]
            ).pow(2).mean()
            if not all(torch.isfinite(value) for value in (
                joint_mse, joint_sham_mse, joint_sham_distance,
            )):
                raise ValueError(f"Joint patch for {layer_a}, {layer_b} produced non-finite metrics")
            pair_name = f"{layer_a}__AND__{layer_b}"
            mse_a = adv_mse.new_tensor(row[f"{layer_a}.patched_mse_scaled"])
            mse_b = adv_mse.new_tensor(row[f"{layer_b}.patched_mse_scaled"])
            candidate_blocked_mse = per_sample_mse(
                candidate_clean_control_attacked_pred
            )[0]
            candidate_blocked_clean_distance = (
                candidate_clean_control_attacked_pred - clean_pred[sample : sample + 1]
            ).pow(2).mean()
            if not all(torch.isfinite(value) for value in (
                candidate_blocked_mse, candidate_blocked_clean_distance,
            )):
                raise ValueError(
                    f"Candidate/control mixed patch for {layer_a}, {layer_b} "
                    "produced non-finite metrics"
                )
            row[f"{pair_name}.joint_patched_mse_scaled"] = float(joint_mse.item())
            row[f"{pair_name}.joint_sham_mse_scaled"] = float(joint_sham_mse.item())
            row[f"{pair_name}.joint_sham_prediction_distance_scaled"] = float(
                joint_sham_distance.item()
            )
            row[f"{pair_name}.factorial_interaction_mse_scaled"] = float(
                (joint_mse - mse_a - mse_b + adv_mse[sample]).item()
            )
            row[f"{pair_name}.candidate_clean_control_attacked_mse_scaled"] = float(
                candidate_blocked_mse.item()
            )
            row[
                f"{pair_name}.candidate_clean_control_attacked_recovery_mse_scaled"
            ] = float((adv_mse[sample] - candidate_blocked_mse).item())
            row[
                f"{pair_name}.candidate_clean_control_attacked_clean_forecast_distance_scaled"
            ] = float(candidate_blocked_clean_distance.item())
            row[
                f"{pair_name}.downstream_control_recompute_benefit_mse_scaled"
            ] = float((candidate_blocked_mse - mse_a).item())
            row[
                f"{pair_name}.downstream_control_recompute_clean_distance_change_scaled"
            ] = float(
                candidate_blocked_clean_distance
                - float(row[f"{layer_a}.patched_clean_forecast_mse_scaled"])
            )
        rows.append(row)
    return rows


def run() -> None:
    args = parse_args()
    started = time.time()
    support_policy = getattr(args, "support_policy", "tsa")
    support_seed = getattr(args, "support_seed", None)
    epsilon_reference = getattr(args, "tsa_epsilon_reference", "shared_scaler_std")
    input_corruption = getattr(args, "input_corruption", "tsa_sparse")
    attack_objective = getattr(args, "attack_objective", "clean_forecast_divergence")
    if support_seed is None:
        support_seed = args.seed
    if args.mode == "train":
        raise ValueError("Activation patching never trains; provide a trained checkpoint or a zero-shot model.")
    if args.attack_method != "TSA":
        raise ValueError("This runner currently evaluates TSA only.")
    if input_corruption not in {"tsa_sparse", "chunk_shuffle"}:
        raise ValueError(f"Unsupported input corruption: {input_corruption}")
    if input_corruption == "chunk_shuffle" and attack_objective != "clean_forecast_divergence":
        raise ValueError("attack_objective applies only to sparse TSA attacks")
    if input_corruption == "chunk_shuffle":
        if support_policy != "tsa":
            raise ValueError("support_policy applies only to sparse attack corruptions")
        if args.chunk_size <= 0 or args.seq_len % args.chunk_size:
            raise ValueError("chunk_size must be positive and divide seq_len")
        if args.seq_len // args.chunk_size < 2:
            raise ValueError("chunk_shuffle requires at least two temporal chunks")
        if getattr(args, "reoptimize_attack_under_zero_ablation", False):
            raise ValueError("Attack re-optimization is not defined for chunk_shuffle")
    if support_policy != "tsa" and args.tsa_perturbation_mode != "additive":
        raise ValueError("Fixed temporal-support comparisons require additive perturbations.")
    if (
        input_corruption == "tsa_sparse"
        and epsilon_reference == "series_train_std"
        and args.tsa_perturbation_mode != "additive"
    ):
        raise ValueError("series_train_std epsilon reference requires additive perturbations")
    if (
        input_corruption == "tsa_sparse"
        and epsilon_reference == "series_train_std"
        and args.scaling != "shared"
    ):
        raise ValueError("series_train_std epsilon reference requires the checkpoint's shared input scaling")
    if args.attack_max_samples <= 0:
        raise ValueError("Set --attack_max_samples to a positive sample count.")

    set_seed(args.seed)
    source = args.data_path or args.dataset or "sample_data"
    scaler_fit_path = getattr(args, "scaler_fit_path", None)
    source_path = Path(source)
    source_manifest_sha256 = (
        hashlib.sha256(source_path.read_bytes()).hexdigest()
        if source_path.is_file() and source_path.suffix.lower() == ".json"
        else None
    )
    loader, _scaler = get_dataloader_and_scaler(
        source, args.seq_len, args.pred_len, batch_size=1, flag="test",
        train_ratio=args.train_ratio, val_ratio=args.val_ratio, scaling=args.scaling,
        scaler_fit_path=scaler_fit_path,
    )
    dataset = loader.dataset
    experiment_name = args.experiment_name or f"{Path(source).stem}_{args.model_name}_tsa"
    run_dir = (
        Path(args.output_dir) / f"{experiment_name}_activation_patching" / f"seed_{args.seed}"
    )
    ensure_output_available(run_dir)
    manifest_path = Path(args.sample_manifest) if args.sample_manifest else run_dir / "sample_manifest.json"

    c_in = int(np.asarray(_scaler.mean).shape[-1]) if np.asarray(_scaler.mean).ndim else 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_tsfm_wrapper(
        args.model_name, args.seq_len, args.pred_len, c_in,
        checkpoint_path=args.checkpoint_path, model_id=args.model_id,
    ).to(device)
    if not args.checkpoint_path and getattr(model, "training_strategy", "full") != "zero_shot":
        raise ValueError(f"A trained --checkpoint_path is required for {args.model_name}; this runner does not train.")
    model.eval()

    layers = _resolve_target_layers(model, args.target_layers, max_depth=args.max_depth)
    if not layers:
        raise ValueError("No patch layers resolved")
    interaction_pairs = resolve_patch_interaction_pairs(
        model, getattr(args, "patch_interaction_pairs", None), layers
    )
    indices = load_or_create_manifest(
        dataset,
        args.attack_max_samples,
        args.seq_len + args.pred_len,
        manifest_path,
        context={
            "dataset": source,
            "seq_len": args.seq_len,
            "pred_len": args.pred_len,
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
            "scaling": args.scaling,
            "scaler_fit_path": scaler_fit_path,
            "dataset_manifest_sha256": source_manifest_sha256,
        },
    )
    observer = TSFMObserver(model, layers)
    donor_map = (
        nearest_nonoverlapping_same_series_donors(
            dataset, indices, args.seq_len + args.pred_len
        )
        if getattr(args, "donor_activation_control", False) else {}
    )
    donor_activation_bank = {}
    donor_clean_prediction_bank = {}
    for donor_index in sorted(set(donor_map.values())):
        donor_x, _ = dataset[donor_index]
        donor_acts = observer.capture_activations(donor_x.unsqueeze(0).to(device))
        with torch.no_grad():
            donor_clean_prediction_bank[donor_index] = model(
                donor_x.unsqueeze(0).to(device)
            ).cpu()
        missing_donors = [layer for layer in layers if layer not in donor_acts]
        if missing_donors:
            raise ValueError(f"No donor activations captured for layer(s): {missing_donors}")
        donor_activation_bank[donor_index] = {
            layer: donor_acts[layer].cpu() for layer in layers
        }
    attacker_kwargs = {
        "candidate_batch_size": args.tsa_candidate_batch_size,
        "perturbation_mode": getattr(args, "tsa_perturbation_mode", "relative"),
    }
    if support_policy == "tsa":
        attacker = TSAttacker(
            model, nn.MSELoss(), args.tau, args.epsilon, args.attack_max_iter,
            model.is_channel_independent, **attacker_kwargs,
        )
    else:
        attacker = FixedSupportAttacker(
            model, nn.MSELoss(), args.tau, args.epsilon, args.attack_max_iter,
            model.is_channel_independent, support_policy=support_policy,
            support_seed=support_seed, **attacker_kwargs,
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    epsilon_reference_by_series = {}
    for dataset_index in indices:
        x, y = dataset[dataset_index]
        series_id, start = dataset.valid_indices[dataset_index]
        if input_corruption == "chunk_shuffle":
            epsilon_scaled_cap = None
            epsilon_raw_cap = None
            corrupted_input = chunk_shuffle_context(
                x.unsqueeze(0).to(device), args.chunk_size, support_seed + dataset_index
            )
        elif epsilon_reference == "series_train_std":
            epsilon_scaled, epsilon_raw, train_std_raw, train_length = series_train_std_epsilon(
                dataset.data_list[series_id], args.train_ratio, args.epsilon, _scaler.std
            )
            attacker.epsilon = torch.as_tensor(
                epsilon_scaled, device=device, dtype=x.dtype
            )
            epsilon_reference_by_series[str(series_id)] = {
                "train_prefix_samples": train_length,
                "train_std_raw_by_feature": train_std_raw.tolist(),
                "epsilon_scaled_by_feature": epsilon_scaled.tolist(),
                "epsilon_raw_by_feature": epsilon_raw.tolist(),
            }
            epsilon_scaled_cap = float(epsilon_scaled.max())
            epsilon_raw_cap = float(epsilon_raw.max())
        else:
            attacker.epsilon = args.epsilon
            epsilon_scaled_cap = float(args.epsilon)
            epsilon_raw_cap = float(args.epsilon * np.asarray(_scaler.std).max())
        batch_rows = evaluate_patch_batch(
            model, attacker, observer,
            x.unsqueeze(0).to(device), y.unsqueeze(0).to(device), layers,
            scaler=_scaler, series_ids=[series_id], sample_indices=[dataset_index],
            donor_activations=(
                [donor_activation_bank[donor_map[dataset_index]]]
                if donor_map else None
            ),
            donor_clean_predictions=(
                [donor_clean_prediction_bank[donor_map[dataset_index]]]
                if donor_map else None
            ),
            donor_indices=([donor_map[dataset_index]] if donor_map else None),
            reverse_activation_patch_control=getattr(
                args, "reverse_activation_patch_control", False
            ),
            zero_activation_ablation=getattr(args, "zero_activation_ablation", False),
            reoptimize_attack_under_zero_ablation=getattr(
                args, "reoptimize_attack_under_zero_ablation", False
            ),
            patch_interaction_pairs=interaction_pairs,
            corrupted_input=(corrupted_input if input_corruption == "chunk_shuffle" else None),
            corruption_name=input_corruption,
            attack_objective=attack_objective,
        )
        row = batch_rows[0]
        row.update({
            "dataset_index": dataset_index,
            "series_id": series_id,
            "start": start,
            "epsilon_reference": (
                epsilon_reference if input_corruption == "tsa_sparse" else None
            ),
            "epsilon_fraction": args.epsilon if input_corruption == "tsa_sparse" else None,
            "epsilon_scaled_linf_cap": epsilon_scaled_cap,
            "epsilon_raw_linf_cap": epsilon_raw_cap,
        })
        rows.append(row)

    with (run_dir / "activation_patching.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize_rows(rows, layers)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    git_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip() or None
    git_dirty = bool(subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=False
    ).stdout.strip())
    metadata = {
        "model": args.model_name,
        "checkpoint": args.checkpoint_path,
        "dataset": source,
        "dataset_manifest_sha256": source_manifest_sha256,
        "seed": args.seed,
        "device": str(device),
        "metric_space": "standardized",
        "interpretation": "Same-sample activation patch effects. Each ordered pair is candidate then downstream control. The mixed patch restores the candidate activation while holding the control at its attacked activation; its contrast with candidate-only patching diagnoses the effect of allowing the downstream control to recompute, but is a hybrid-state intervention, not pure mediation or an identified information path. Factorial interaction is joint-patch MSE minus both single-patch MSEs plus attacked MSE and quantifies non-additivity for the selected pair.",
        "layers": layers,
        "patch_interaction_pairs": interaction_pairs,
        "reverse_activation_patch_control": bool(
            getattr(args, "reverse_activation_patch_control", False)
        ),
        "zero_activation_ablation": bool(
            getattr(args, "zero_activation_ablation", False)
        ),
        "reoptimize_attack_under_zero_ablation": bool(
            getattr(args, "reoptimize_attack_under_zero_ablation", False)
        ),
        "donor_activation_control": {
            "enabled": bool(donor_map),
            "mapping": [
                {
                    "dataset_index": index,
                    "series_id": dataset.valid_indices[index][0],
                    "start": dataset.valid_indices[index][1],
                    "donor_dataset_index": donor_map[index],
                    "donor_series_id": dataset.valid_indices[donor_map[index]][0],
                    "donor_start": dataset.valid_indices[donor_map[index]][1],
                    "nonoverlap_gap": abs(
                        dataset.valid_indices[index][1]
                        - dataset.valid_indices[donor_map[index]][1]
                    ),
                }
                for index in indices
            ] if donor_map else [],
            "rule": "nearest unselected window in the same series with non-overlapping input+forecast span; ties prefer the later window",
        },
        "samples": len(rows),
        "started_unix": started,
        "duration_seconds": time.time() - started,
        "indices": indices,
        "sample_manifest": str(manifest_path),
        "window": {"seq_len": args.seq_len, "pred_len": args.pred_len},
        "attack": {
            "name": "TSA" if input_corruption == "tsa_sparse" else "chunk_shuffle_reference",
            "objective": attack_objective if input_corruption == "tsa_sparse" else None,
            "support_policy": support_policy if input_corruption == "tsa_sparse" else None,
            "support_seed": support_seed if input_corruption == "tsa_sparse" and support_policy == "random" else None,
            "tau": args.tau if input_corruption == "tsa_sparse" else None,
            "epsilon": args.epsilon if input_corruption == "tsa_sparse" else None,
            "epsilon_reference": epsilon_reference if input_corruption == "tsa_sparse" else None,
            "epsilon_definition": (
                (
                    "fraction of each evaluation series train-prefix standard deviation in raw units"
                    if epsilon_reference == "series_train_std"
                    else "additive epsilon in shared-scaler model-input coordinates"
                ) if input_corruption == "tsa_sparse" else None
            ),
            "perturbation_mode": getattr(args, "tsa_perturbation_mode", "relative") if input_corruption == "tsa_sparse" else None,
            "max_iter": args.attack_max_iter if input_corruption == "tsa_sparse" else None,
            "candidate_batch_size": args.tsa_candidate_batch_size if input_corruption == "tsa_sparse" else None,
            "chunk_size": args.chunk_size if input_corruption == "chunk_shuffle" else None,
            "chunk_permutation_seed": "support_seed + dataset_index" if input_corruption == "chunk_shuffle" else None,
        },
        "scaling": args.scaling,
        "scaler": {
            "fit_path": scaler_fit_path or source,
            "mean": np.asarray(_scaler.mean).tolist(),
            "std": np.asarray(_scaler.std).tolist(),
        },
        "series_train_std_epsilon_reference": {
            "fraction": args.epsilon,
            "series_by_id": epsilon_reference_by_series,
        } if input_corruption == "tsa_sparse" and epsilon_reference == "series_train_std" else None,
        "arguments": vars(args),
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_device": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "git_commit": git_commit,
        "git_worktree_dirty": git_dirty,
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} non-overlapping sample records to {run_dir}")


if __name__ == "__main__":
    run()
