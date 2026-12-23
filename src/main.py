from __future__ import annotations

import argparse
import csv
import os
import json
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional
import gc
import random
import re
import subprocess

import numpy as np
import torch
from torch import Tensor, nn
import torch.optim as optim

try:
    from model import load_tsfm_wrapper, SUPPORTED_MODELS
except ImportError:
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from model import load_tsfm_wrapper, SUPPORTED_MODELS

def _perturbation_metrics(clean, adversarial, scaler):
    """Measure realized input changes, separately from attack support masks."""
    delta = adversarial - clean
    raw_delta = scaler.inverse_transform(adversarial) - scaler.inverse_transform(clean)
    changed = delta != 0
    metrics = {
        "perturbation_changed_elements": changed.flatten(1).sum(1),
        "perturbation_changed_timesteps": changed.any(dim=-1).sum(1),
    }
    for space, difference in (("standardized", delta), ("raw", raw_delta)):
        flat = difference.flatten(1)
        metrics[f"perturbation_{space}_linf"] = flat.abs().amax(1)
        metrics[f"perturbation_{space}_l2"] = flat.norm(p=2, dim=1)
    return metrics


@dataclass
class MetricAccumulator:
    sum_sq_err: float = 0.0
    sum_abs_err: float = 0.0
    n_elem: int = 0

    def update(self, y_pred: Tensor, y_true: Tensor) -> None:
        diff = y_pred - y_true
        self.sum_sq_err += float((diff * diff).sum().item())
        self.sum_abs_err += float(diff.abs().sum().item())
        self.n_elem += int(diff.numel())

    def mse(self) -> float: return self.sum_sq_err / max(1, self.n_elem)
    def mae(self) -> float: return self.sum_abs_err / max(1, self.n_elem)


class SelectionAccumulator:
    """Accumulate TSA-selected relative time indices across evaluated samples."""

    def __init__(self, seq_len: int):
        self.seq_len = seq_len
        self.masks: List[np.ndarray] = []
        self.counts = np.zeros(seq_len, dtype=np.int64)
        self.cooccurrence = np.zeros((seq_len, seq_len), dtype=np.int64)

    def update(self, selected_mask: Tensor) -> None:
        mask = selected_mask.detach().to(device="cpu", dtype=torch.bool).numpy()
        if mask.ndim != 2 or mask.shape[1] != self.seq_len:
            raise ValueError(
                f"Expected selection mask shaped (batch, {self.seq_len}), got {mask.shape}."
            )
        for sample_mask in mask:
            binary = sample_mask.astype(np.int64, copy=False)
            self.masks.append(sample_mask.copy())
            self.counts += binary
            self.cooccurrence += np.outer(binary, binary)

    @property
    def num_samples(self) -> int:
        return len(self.masks)

    def frequencies(self) -> np.ndarray:
        return self.counts / max(1, self.num_samples)

    def cooccurrence_frequencies(self) -> np.ndarray:
        return self.cooccurrence / max(1, self.num_samples)

def set_seed(seed: int = 2024):
    """Fix all random seeds to improve experiment reproducibility."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _sparse_time_augmentation(
    x: Tensor, tau: int, epsilon: float, probability: float
) -> Tensor:
    """Randomly scale up to ``tau`` time steps per selected training sample."""
    if tau < 0 or epsilon < 0 or not 0.0 <= probability <= 1.0:
        raise ValueError("Defense requires tau >= 0, epsilon >= 0, and probability in [0, 1].")
    if tau == 0 or epsilon == 0 or probability == 0:
        return x

    augmented = x.clone()
    rows = torch.where(torch.rand(x.shape[0], device=x.device) < probability)[0]
    count = min(tau, x.shape[1])
    if rows.numel() == 0 or count == 0:
        return augmented

    indices = torch.rand(rows.numel(), x.shape[1], device=x.device).topk(count, dim=1).indices
    factors = torch.empty(rows.numel(), count, 1, device=x.device, dtype=x.dtype).uniform_(
        1.0 - epsilon, 1.0 + epsilon
    )
    augmented[rows[:, None], indices] *= factors
    return augmented


def _auto_select_target_layers(model: nn.Module, max_depth: Optional[int] = None) -> List[str]:
    """
    Automatically select key target layers for monitoring layer divergence.
    Strictly respects max_depth when specified to isolate modules at the exact declared depth level.
    """
    preferred_types = (nn.Linear, nn.Conv1d, nn.MultiheadAttention, nn.LayerNorm)
    llama_types = ("LlamaRMSNorm", "LlamaAttention", "LlamaMLP")
    
    raw_candidates = []

    for name, m in model.named_modules():
        if not name:  # Skip top-level root model itself
            continue

        clean_name = name
        if clean_name.startswith("model.model."):
            clean_name = clean_name[len("model.model."):]
        elif clean_name.startswith("model."):
            clean_name = clean_name[len("model."):]

        # Strip numerical list indices (e.g. '.0', '.1') so ModuleList blocks (e.g. encoder.block.0) 
        # are counted at their structural parent level depth
        clean_name_no_idx = re.sub(r'\.\d+', '', clean_name)
        rel_depth = clean_name_no_idx.count('.') + 1

        # If max_depth is set, strictly restrict candidate selection to modules within max_depth
        if max_depth is not None:
            if rel_depth <= max_depth:
                raw_candidates.append((name, rel_depth, m))
        else:
            # Default auto selection when max_depth is None
            if isinstance(m, preferred_types) or m.__class__.__name__ in llama_types:
                raw_candidates.append((name, rel_depth, m))

    # If max_depth is specified, filter out parent containers whose children are also within depth <= max_depth
    # so we monitor the actual deepest components at that declared depth tier.
    candidate_names = [c[0] for c in raw_candidates]
    
    if max_depth is not None:
        # Keep non-overlapping modules up to max_depth
        final_names = []
        for name in candidate_names:
            if not any(other.startswith(name + ".") for other in candidate_names):
                final_names.append(name)
        candidate_names = final_names

    # Order candidates by their actual forward appearance in model.named_modules()
    all_module_names = [n for n, _ in model.named_modules()]
    candidate_names = sorted(candidate_names, key=lambda n: all_module_names.index(n) if n in all_module_names else 9999)

    print(f"🔍 Automatically selected monitoring layers: {len(candidate_names)} layers (strictly max_depth={max_depth})")
    return candidate_names


def _parse_target_layers(target_layers: Optional[str]) -> Optional[List[str]]:
    if target_layers is None:
        return None

    value = target_layers.strip()
    if not value or value.lower() == "auto":
        return None

    parsed_layers = [layer.strip() for layer in value.split(",") if layer.strip()]
    if not parsed_layers:
        return None
    return parsed_layers


def _resolve_target_layers(model: nn.Module, target_layers: Optional[str], max_depth: Optional[int] = None) -> List[str]:
    parsed_layers = _parse_target_layers(target_layers)
    if parsed_layers is None:
        return _auto_select_target_layers(model, max_depth=max_depth)

    available_layers = [name for name, _ in model.named_modules() if name]
    resolved_layers: List[str] = []
    unresolved_layers: List[str] = []

    for requested_layer in parsed_layers:
        exact_matches = [name for name in available_layers if name == requested_layer]
        suffix_matches = [name for name in available_layers if name.endswith(f".{requested_layer}") or name.endswith(requested_layer)]

        matches = exact_matches or suffix_matches
        if len(matches) == 1:
            resolved_layers.append(matches[0])
        elif len(matches) > 1:
            unresolved_layers.append(
                f"{requested_layer} (ambiguous: {', '.join(matches[:5])})"
            )
        else:
            unresolved_layers.append(requested_layer)

    if unresolved_layers:
        available_preview = ", ".join(available_layers[:30])
        raise ValueError(
            "Unknown target layer(s): "
            + ", ".join(unresolved_layers)
            + f"\nAvailable layer names include: {available_preview}"
        )

    print(f"🎯 Using manually selected monitoring layers: {len(resolved_layers)} layers")
    return resolved_layers


def _print_model_architecture(model: nn.Module) -> None:
    target_model = getattr(model, "model", model)
    print(f"=== {target_model.__class__.__name__} architecture (named_modules) ===")
    for name, module in target_model.named_modules():
        if name:
            indent = "  " * name.count(".")
            print(f"{indent}- {name} : {module.__class__.__name__}")


def train_model(
        wrapper: nn.Module,
        data_path: str,
        seq_len: int,
        pred_len: int,
        batch_size: int,
        epochs: int,
        lr: float,
        device: torch.device,
        head_only: bool = False,
        use_wandb: bool = False,
        patience: int = 3,
        checkpoint_output_path: Optional[str] = None,
        train_ratio: float = 0.7,
        val_ratio: float = 0.1,
        defense: str = "none",
        defense_probability: float = 0.5,
        defense_tau: int = 9,
        defense_epsilon: float = 0.1,
        defense_lambda: float = 1.0,
        scaling: str = "shared",
    ):
    """
        Automatic training helper. For head-only models, only the prediction head is trained.

    Args:
            wrapper: Model wrapper.
            data_path: Training data path.
            seq_len: Input sequence length.
            pred_len: Prediction horizon.
            batch_size: Batch size.
            epochs: Number of epochs.
            lr: Learning rate.
            device: Device.
            head_only: Whether to train only parameters whose name contains ``head``.
            use_wandb: Whether to use WandB.
    Returns:
            Tuple[nn.Module, dict]: Trained model and best validation metadata.
    """
    try:
        from data import get_dataloader_and_scaler
    except ImportError:
        import sys
        sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        from data import get_dataloader_and_scaler

    from tqdm import tqdm
    if use_wandb:
        import wandb

    print(f"\n🚀 [Auto-Train] Loading training data ({data_path})...")
    loader_kwargs = {"train_ratio": train_ratio, "val_ratio": val_ratio, "scaling": scaling}
    train_loader, _ = get_dataloader_and_scaler(
        data_path, seq_len, pred_len, batch_size, flag='train', **loader_kwargs
    )
    val_loader, _ = get_dataloader_and_scaler(
        data_path, seq_len, pred_len, batch_size, flag='val', **loader_kwargs
    )
    if len(train_loader.dataset) == 0:
        raise ValueError("The training split does not contain any valid windows.")
    if len(val_loader.dataset) == 0:
        raise ValueError("The validation split does not contain any valid windows.")

    wrapper.train()

    if head_only:
        print("❄️ Freezing the backbone and training only the prediction head (linear probing).")
        for name, param in wrapper.named_parameters():
            if "head" in name:
                param.requires_grad = True  # Train the head only.
            else:
                param.requires_grad = False # Freeze the backbone.
    else:
        for p in wrapper.parameters():
            p.requires_grad = True

    # Pass only trainable parameters to the optimizer.
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, wrapper.parameters()), lr=lr)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    best_state = None

    print(f"=== Auto-Training Start ({epochs} Epochs) ===")
    for epoch in range(epochs):
        total_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)
        for batch_idx, (batch_x, batch_y) in enumerate(pbar):
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            clean_loss = criterion(wrapper(batch_x), batch_y)
            if defense == "sparse_augmentation" and all((
                defense_probability, defense_tau, defense_epsilon, defense_lambda
            )):
                augmented_x = _sparse_time_augmentation(
                    batch_x, defense_tau, defense_epsilon, defense_probability
                )
                augmented_loss = criterion(wrapper(augmented_x), batch_y)
                loss = (clean_loss + defense_lambda * augmented_loss) / (1.0 + defense_lambda)
            else:
                loss = clean_loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

        avg_loss = total_loss / len(train_loader)
        wrapper.eval()
        val_loss_sum = 0.0
        val_elements = 0
        with torch.no_grad():
            for val_x, val_y in val_loader:
                val_x, val_y = val_x.to(device), val_y.to(device)
                val_pred = wrapper(val_x)
                val_loss_sum += float((val_pred - val_y).pow(2).sum().item())
                val_elements += int(val_y.numel())
        val_loss = val_loss_sum / max(1, val_elements)
        wrapper.train()

        print(
            f"  Epoch [{epoch+1}/{epochs}] - Train MSE: {avg_loss:.4f} "
            f"| Validation MSE: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in wrapper.model.state_dict().items()
            }
            if checkpoint_output_path:
                Path(checkpoint_output_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save(best_state, checkpoint_output_path)
        else:
            epochs_without_improvement += 1

        if use_wandb:
            wandb.log({
                "train/loss": avg_loss,
                "train/epoch": epoch+1,
                "validation/mse": val_loss,
            })

        if patience > 0 and epochs_without_improvement >= patience:
            print(f"  Early stopping after {epoch + 1} epochs (patience={patience}).")
            break

    if best_state is None:
        raise RuntimeError("Training finished without producing a validation checkpoint.")
    wrapper.model.load_state_dict(best_state, strict=True)

    wrapper.eval()
    for p in wrapper.parameters():
        p.requires_grad = False
    print("=== Auto-Training Complete ===\n")
    return wrapper, {"best_validation_mse": best_val_loss, "best_epoch": best_epoch}


CONFIG_KEY_MAP = {
    "experiment.name": "experiment_name",
    "experiment.output_dir": "output_dir",
    "experiment.mode": "mode",
    "dataset.name": "dataset",
    "dataset.path": "data_path",
    "dataset.scaler_fit_path": "scaler_fit_path",
    "dataset.seq_len": "seq_len",
    "dataset.pred_len": "pred_len",
    "dataset.train_ratio": "train_ratio",
    "dataset.val_ratio": "val_ratio",
    "model.name": "model_name",
    "model.checkpoint_path": "checkpoint_path",
    "model.model_id": "model_id",
    "training.epochs": "train_epochs",
    "training.batch_size": "train_batch_size",
    "training.learning_rate": "learning_rate",
    "training.early_stopping_patience": "early_stopping_patience",
    "training.selection_metric": "selection_metric",
    "defense.name": "defense",
    "defense.probability": "defense_probability",
    "defense.tau": "defense_tau",
    "defense.epsilon": "defense_epsilon",
    "defense.lambda": "defense_lambda",
    "attack.name": "attack_method",
    "dataset.scaling": "scaling",
    "attack.tau": "tau",
    "attack.epsilon": "epsilon",
    "attack.perturbation_mode": "tsa_perturbation_mode",
    "attack.epsilon_reference": "tsa_epsilon_reference",
    "attack.max_iterations": "attack_max_iter",
    "attack.candidate_batch_size": "tsa_candidate_batch_size",
    "attack.support_policy": "support_policy",
    "attack.support_seed": "support_seed",
    "attack.pgd_alpha": "pgd_alpha",
    "attack.pgd_steps": "pgd_steps",
    "evaluation.seed": "seed",
    "evaluation.batch_size": "batch_size",
    "evaluation.max_batches": "max_batches",
    "evaluation.target_layers": "target_layers",
    "evaluation.max_depth": "max_depth",
    "evaluation.attack_max_samples": "attack_max_samples",
    "evaluation.sample_manifest": "sample_manifest",
    "evaluation.donor_activation_control": "donor_activation_control",
    "evaluation.reverse_activation_patch_control": "reverse_activation_patch_control",
    "evaluation.zero_activation_ablation": "zero_activation_ablation",
    "evaluation.reoptimize_attack_under_zero_ablation": "reoptimize_attack_under_zero_ablation",
    "evaluation.patch_interaction_pairs": "patch_interaction_pairs",
    "evaluation.checkpoint_every": "checkpoint_every",
}


def load_config_defaults(config_path: str) -> Dict[str, object]:
    """Load a nested experiment JSON and translate it to CLI argument names."""
    with open(config_path, "r", encoding="utf-8") as config_file:
        config = json.load(config_file)
    if not isinstance(config, dict):
        raise ValueError("The experiment config must contain a JSON object.")

    defaults: Dict[str, object] = {}
    for dotted_key, argument_name in CONFIG_KEY_MAP.items():
        value = config
        for part in dotted_key.split("."):
            if not isinstance(value, dict) or part not in value:
                break
            value = value[part]
        else:
            defaults[argument_name] = value
    return defaults

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TSFM Robustness Benchmark with WandB")
    parser.add_argument("--config", type=str, default=None, help="Path to a JSON experiment config")
    parser.add_argument("--data_path", type=str, default=None, help="Path to data file/directory, or benchmark dataset name")
    parser.add_argument(
        "--scaler_fit_path", type=str, default=None,
        help="Source whose train prefixes fit a shared scaler for evaluation data.",
    )
    parser.add_argument("--dataset", type=str, default=None, choices=["ETTh1", "ETTh2", "ETTm1", "ETTm2"], help="Verified benchmark dataset name (ETTh1, ETTh2, ETTm1, ETTm2)")
    parser.add_argument("--model_name", type=str, default="PatchTST", choices=list(SUPPORTED_MODELS.keys()))
    parser.add_argument("--scaling", choices=["shared", "series"], default="shared")
    parser.add_argument("--attack_method", type=str, default="TSA", choices=["TSA", "SparseRandom", "SparseTail", "GWN", "FGSM", "PGD"])
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--pred_len", type=int, default=48)
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--tau", type=int, default=9)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument(
        "--tsa_perturbation_mode",
        choices=["relative", "additive"],
        default="relative",
        help="Relative multiplicative TSA (legacy) or additive L-infinity budget in model-input space.",
    )
    parser.add_argument("--attack_max_iter", type=int, default=5)
    parser.add_argument(
        "--tsa_candidate_batch_size",
        type=int,
        default=16,
        help="Number of TSA candidate time steps evaluated together per sample.",
    )
    parser.add_argument(
        "--support_policy",
        choices=["tsa", "random", "early", "middle", "recent", "tail"],
        default="tsa",
        help="Use TSA-selected support or a fixed temporal support for activation-patching controls.",
    )
    parser.add_argument(
        "--support_seed",
        type=int,
        default=None,
        help="Seed for deterministic random fixed-support controls; defaults to --seed.",
    )
    parser.add_argument("--pgd_alpha", type=float, default=0.02, help="Step size for PGD attack")
    parser.add_argument("--pgd_steps", type=int, default=10, help="Number of iterations for PGD attack")
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument(
        "--mode",
        choices=["auto", "train", "evaluate", "attack"],
        default="auto",
        help="Run the legacy automatic flow, training only, clean evaluation only, or attack only.",
    )
    parser.add_argument(
        "--attack_max_samples",
        type=int,
        default=0,
        help="Attack a deterministic subset of at most this many test samples (0 means all).",
    )
    parser.add_argument(
        "--sample_manifest",
        type=str,
        default=None,
        help="JSON file containing shared test dataset indices; generated when absent.",
    )
    parser.add_argument(
        "--donor_activation_control",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also patch each attacked window with the same-layer clean activation from another window of the same series.",
    )
    parser.add_argument(
        "--reverse_activation_patch_control",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also patch each clean input with its same-sample TSA activation as a reverse-direction diagnostic.",
    )
    parser.add_argument(
        "--zero_activation_ablation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Measure clean and attacked forecasts with each monitored module output set to zero.",
    )
    parser.add_argument(
        "--reoptimize_attack_under_zero_ablation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Re-run TSA separately while each monitored module output is clamped to zero.",
    )
    parser.add_argument(
        "--patch_interaction_pairs",
        type=json.loads,
        default=None,
        help='JSON list of ordered [candidate, downstream-control] pairs for factorial and control-held-attacked patching, e.g. [["candidate_layer","control_layer"]].',
    )
    parser.add_argument("--resume", action="store_true", help="Resume from progress.pt in the run directory.")
    parser.add_argument(
        "--checkpoint_every",
        type=int,
        default=10,
        help="Persist resumable progress every N evaluation batches.",
    )
    parser.add_argument(
        "--c_in",
        type=int,
        default=None,
        help="Number of input channels/features. Required for architecture inspection mode.",
    )
    
    # Auto-training and seed settings
    parser.add_argument("--checkpoint_path", type=str, default=None, help="Path to pre-trained weights")
    parser.add_argument(
        "--model_id",
        type=str,
        default=None,
        help="Official model identifier or directory (used by hub-backed models such as TimesFM).",
    )
    parser.add_argument("--train_epochs", type=int, default=10)
    parser.add_argument("--train_batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--early_stopping_patience", type=int, default=3)
    parser.add_argument("--selection_metric", choices=["val_mse"], default="val_mse")
    parser.add_argument("--defense", choices=["none", "sparse_augmentation"], default="none")
    parser.add_argument("--defense_probability", type=float, default=0.5)
    parser.add_argument("--defense_tau", type=int, default=9)
    parser.add_argument("--defense_epsilon", type=float, default=0.1)
    parser.add_argument("--defense_lambda", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--memo", type=str, default=None)
    parser.add_argument(
        "--target_layers",
        type=str,
        default=None,
        help="Comma-separated layer names to monitor. Use 'auto' or omit the argument to keep automatic selection.",
    )
    parser.add_argument(
        "--max_depth",
        type=int,
        default=None,
        help="Maximum depth of module hierarchy for automatic layer selection (e.g., 2 for high-level component monitoring).",
    )
    parser.add_argument(
        "--show_model_architecture",
        action="store_true",
        help="Print the unified model architecture and exit before running attacks.",
    )

    # WandB settings
    parser.add_argument("--use_wandb", action="store_true", help="Enable WandB logging")
    parser.add_argument("--project_name", type=str, default="TSFM-Robustness")
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--llm_model", type=str, default="meta-llama/Llama-3.2-3B", help="HuggingFace model name for LLMTime")

    # Visualization settings
    parser.add_argument("--plot_results", action="store_true", help="Generate and save comparison plots for time-series and layer divergence")
    parser.add_argument("--plot_dir", type=str, default="results/plots", help="Directory to save generated plot images")
    return parser


def parse_args(argv=None):
    """Parse CLI arguments, with explicit CLI values overriding JSON config values."""
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=str, default=None)
    config_args, _ = config_parser.parse_known_args(argv)

    parser = build_arg_parser()
    if config_args.config:
        parser.set_defaults(**load_config_defaults(config_args.config))
    return parser.parse_args(argv)


def save_experiment_outputs(
    run_dir: Path,
    args,
    summary,
    layer_summary,
    selection_summary: Optional[SelectionAccumulator] = None,
    sample_records: Optional[List[Dict[str, object]]] = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(vars(args), file, indent=2, ensure_ascii=False)
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    with (run_dir / "layer_metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["layer", "mse", "cos_dist", "norm_ratio", "l_inf"]
        )
        writer.writeheader()
        for layer, metrics in layer_summary.items():
            writer.writerow({"layer": layer, **metrics})

    if sample_records is not None:
        with (run_dir / "sample_metrics.jsonl").open("w", encoding="utf-8") as file:
            for record in sample_records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

    if selection_summary is None:
        return

    frequencies = selection_summary.frequencies()
    with (run_dir / "selection_frequency.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["time_index", "count", "frequency"])
        for time_index in range(selection_summary.seq_len):
            writer.writerow([
                time_index,
                int(selection_summary.counts[time_index]),
                float(frequencies[time_index]),
            ])

    cooccurrence_frequencies = selection_summary.cooccurrence_frequencies()
    with (run_dir / "selection_cooccurrence.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["time_index_a", "time_index_b", "count", "frequency"])
        for time_index_a in range(selection_summary.seq_len):
            for time_index_b in range(selection_summary.seq_len):
                writer.writerow([
                    time_index_a,
                    time_index_b,
                    int(selection_summary.cooccurrence[time_index_a, time_index_b]),
                    float(cooccurrence_frequencies[time_index_a, time_index_b]),
                ])

    with (run_dir / "selection_indices.jsonl").open("w", encoding="utf-8") as file:
        for sample_index, sample_mask in enumerate(selection_summary.masks):
            selected_indices = np.flatnonzero(sample_mask).astype(int).tolist()
            record = {
                "sample_index": sample_index,
                "selected_indices": selected_indices,
            }
            if sample_records is not None and sample_index < len(sample_records):
                record["dataset_index"] = sample_records[sample_index]["dataset_index"]
            file.write(json.dumps(record) + "\n")


def _git_commit() -> Optional[str]:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or None


def _run_signature(args) -> Dict[str, object]:
    ignored = {"resume", "checkpoint_every", "use_wandb", "plot_results", "plot_dir"}
    return {
        "commit": _git_commit(),
        "arguments": {key: value for key, value in vars(args).items() if key not in ignored},
    }


def _sample_indices(dataset_size: int, args, run_dir: Path) -> List[int]:
    manifest_path = Path(args.sample_manifest) if args.sample_manifest else run_dir / "sample_manifest.json"
    subset_requested = args.mode != "evaluate" and bool(args.attack_max_samples or args.sample_manifest)
    if subset_requested and args.sample_manifest and manifest_path.exists():
        content = json.loads(manifest_path.read_text(encoding="utf-8"))
        indices = content["indices"] if isinstance(content, dict) else content
    elif subset_requested and args.attack_max_samples and args.attack_max_samples < dataset_size:
        indices = np.random.default_rng(args.seed).choice(
            dataset_size, size=args.attack_max_samples, replace=False
        ).tolist()
        indices.sort()
    else:
        indices = list(range(dataset_size))

    if len(indices) != len(set(indices)) or any(
        not isinstance(index, int) or index < 0 or index >= dataset_size
        for index in indices
    ):
        raise ValueError("Sample manifest contains duplicate or out-of-range dataset indices.")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps({"dataset_size": dataset_size, "indices": indices}, indent=2),
        encoding="utf-8",
    )
    return indices


def _save_progress(path: Path, state: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    # Store tensors instead of pickled NumPy objects, without changing live accumulators.
    state = state.copy()
    masks = state["selection_masks"]
    if masks is not None:
        state["selection_masks"] = torch.from_numpy(np.stack(masks))
    state["layer_values"] = {
        layer: {name: [torch.from_numpy(chunk) for chunk in chunks]
                for name, chunks in metrics.items()}
        for layer, metrics in state["layer_values"].items()
    }
    torch.save(state, temporary)
    os.replace(temporary, path)


def _restore_progress(path: Path, signature, seq_len: int):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("signature") != signature:
        raise ValueError("Resume refused: commit or experiment arguments differ from progress.pt.")
    clean = MetricAccumulator(**state["clean_metrics"])
    adv = MetricAccumulator(**state["adv_metrics"])
    selection = SelectionAccumulator(seq_len) if state.get("selection_masks") is not None else None
    if selection is not None:
        selection.update(state["selection_masks"])
    for metrics in state["layer_values"].values():
        for name, chunks in metrics.items():
            metrics[name] = [chunk.numpy() for chunk in chunks]
    return state, clean, adv, selection

def main() -> None:
    args = parse_args()
    if args.attack_max_samples < 0:
        raise ValueError("--attack_max_samples must be non-negative.")
    if args.checkpoint_every < 0:
        raise ValueError("--checkpoint_every must be non-negative.")
    if args.defense_tau < 0 or args.defense_epsilon < 0 or args.defense_lambda < 0:
        raise ValueError("Defense tau, epsilon, and lambda must be non-negative.")
    if args.tsa_perturbation_mode != "relative" and args.attack_method not in {
        "TSA", "SparseRandom", "SparseTail"
    }:
        raise ValueError("--tsa_perturbation_mode applies only to sparse TSA attacks.")
    if not 0.0 <= args.defense_probability <= 1.0:
        raise ValueError("--defense_probability must be in [0, 1].")
    
    set_seed(args.seed)
    print(f"🌱 Random seed fixed to: {args.seed}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.show_model_architecture and args.c_in is None:
        raise ValueError("--c_in is required when using --show_model_architecture.")

    data_source = args.data_path if args.data_path is not None else (args.dataset if args.dataset is not None else "sample_data")
    print(f"📊 Using dataset source: {data_source}")
    dataset_name = os.path.basename(os.path.normpath(data_source)).split('.')[0]
    experiment_name = args.experiment_name or (
        f"{dataset_name}_{args.model_name}_{args.attack_method}".lower()
    )
    run_dir = Path(args.output_dir) / experiment_name / f"seed_{args.seed}"
    best_checkpoint_path = run_dir / "best_checkpoint.pth"
    if args.resume and args.checkpoint_path is None and best_checkpoint_path.exists():
        args.checkpoint_path = str(best_checkpoint_path)

    if args.show_model_architecture:
        c_in = int(args.c_in)
    else:
        try:
            from data import get_dataloader_and_scaler
        except ImportError:
            import sys
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))
            from data import get_dataloader_and_scaler

        test_loader, scaler = get_dataloader_and_scaler(
            data_source, args.seq_len, args.pred_len, args.batch_size, flag='test',
            train_ratio=args.train_ratio, val_ratio=args.val_ratio,
            scaling=args.scaling, scaler_fit_path=args.scaler_fit_path,
        )
        c_in = int(np.asarray(scaler.mean).shape[-1]) if np.asarray(scaler.mean).ndim > 0 else 1
    
    # Step 1: load the model.
    model = load_tsfm_wrapper(
        args.model_name,
        args.seq_len,
        args.pred_len,
        c_in,
        checkpoint_path=args.checkpoint_path,
        model_id=args.model_id,
    ).to(device)
    if hasattr(model.model, 'model_name') and args.llm_model:
        model.model.model_name = args.llm_model

    if args.show_model_architecture:
        _print_model_architecture(model)
        return

    try:
        from data import get_dataloader_and_scaler
        from attacker import GWNAttacker, LayerMetricAccumulator, TSAttacker, FixedSupportAttacker, FGSMAttacker, PGDAttacker, TSFMObserver
    except ImportError:
        import sys
        sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        from data import get_dataloader_and_scaler
        from attacker import GWNAttacker, LayerMetricAccumulator, TSAttacker, FixedSupportAttacker, FGSMAttacker, PGDAttacker, TSFMObserver

    from tqdm import tqdm

    if args.use_wandb:
        import wandb
        wandb.init(
            project=args.project_name,
            config=vars(args),
            name=f"{args.model_name}_{args.attack_method}_{time.strftime('%m%d-%H%M')}"
        )
    
    # Step 2: decide whether to auto-train, including MOMENT linear probing.
    is_llmtime = args.model_name.lower().startswith("llm")
    training_strategy = getattr(model, "training_strategy", "full")
    has_weights = args.checkpoint_path is not None and os.path.exists(args.checkpoint_path)
    training_summary = {"best_validation_mse": None, "best_epoch": None}

    if args.mode in {"attack", "evaluate"} and not has_weights and training_strategy != "zero_shot":
        raise ValueError(f"--mode {args.mode} requires --checkpoint_path for {args.model_name}.")
    should_train = args.mode == "train" or (
        args.mode == "auto" and not has_weights and training_strategy != "zero_shot"
    )
    if args.scaler_fit_path and should_train:
        raise ValueError("--scaler_fit_path requires evaluation with an existing checkpoint.")

    if should_train and training_strategy == "zero_shot":
        raise ValueError(f"{args.model_name} does not support this training path.")
    if has_weights and not should_train:
        print(f"ℹ️ Evaluating with the specified weights ({args.checkpoint_path}).")
    elif not should_train:
        print(f"ℹ️ {args.model_name} is a zero-shot forecasting model, so training is skipped.")
    else:
        head_only = training_strategy == "head_only"
        print(
            f"⚠️ Starting {'head-only' if head_only else 'full'} training for "
            f"{args.model_name}."
        )
        model, training_summary = train_model(
            model, data_source, args.seq_len, args.pred_len,
            args.train_batch_size, args.train_epochs, args.learning_rate, device,
            head_only=head_only, use_wandb=args.use_wandb,
            patience=args.early_stopping_patience,
            checkpoint_output_path=str(best_checkpoint_path),
            train_ratio=args.train_ratio, val_ratio=args.val_ratio,
            defense=args.defense,
            defense_probability=args.defense_probability,
            defense_tau=args.defense_tau,
            defense_epsilon=args.defense_epsilon,
            defense_lambda=args.defense_lambda,
            scaling=args.scaling,
        )
        os.makedirs("./weights", exist_ok=True)
        suffix = args.memo or ("head" if head_only else None)
        weight_name = f"{args.model_name}_{dataset_name}{'_' + suffix if suffix else ''}.pth"
        torch.save(model.model.state_dict(), f"./weights/{weight_name}")
        args.checkpoint_path = str(best_checkpoint_path)

    if args.mode == "train":
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(
            json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (run_dir / "training_metrics.json").write_text(
            json.dumps(training_summary, indent=2), encoding="utf-8"
        )
        print(f"💾 Training artifacts saved to: {run_dir}")
        return

    from torch.utils.data import DataLoader, Subset

    all_sample_indices = _sample_indices(len(test_loader.dataset), args, run_dir)
    signature = _run_signature(args)
    signature["sample_indices"] = all_sample_indices
    progress_path = run_dir / "progress.pt"
    processed_samples = 0
    sample_records: List[Dict[str, object]] = []
    elapsed_seconds = 0.0
    clean_metrics, adv_metrics = MetricAccumulator(), MetricAccumulator()
    sparse_attack = args.attack_method in {"TSA", "SparseRandom", "SparseTail"}
    selection_metrics = SelectionAccumulator(args.seq_len) if sparse_attack and args.mode != "evaluate" else None

    if args.resume:
        if not progress_path.exists():
            raise FileNotFoundError(f"Resume state not found: {progress_path}")
        state, clean_metrics, adv_metrics, restored_selection = _restore_progress(
            progress_path, signature, args.seq_len
        )
        if state.get("status") == "completed":
            raise ValueError("This run is already completed; no resume is needed.")
        processed_samples = int(state["processed_samples"])
        if processed_samples > len(all_sample_indices):
            raise ValueError("Resume state contains more samples than the current manifest.")
        sample_records = state["sample_records"]
        elapsed_seconds = float(state.get("elapsed_seconds", 0.0))
        training_summary = state.get("training_summary", training_summary)
        selection_metrics = restored_selection
        print(f"▶️ Resuming after {processed_samples} samples.")

    remaining_indices = all_sample_indices[processed_samples:]
    test_loader = DataLoader(
        Subset(test_loader.dataset, remaining_indices),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
    )

    # Step 3: prepare the attacker. Evaluation mode keeps batched attacks
    # independent when the model contains BatchNorm or dropout layers.
    model.eval()
    perform_attack = args.mode != "evaluate"
    if perform_attack and args.attack_method in {"FGSM", "PGD"} and not getattr(
        model, "supports_input_gradients", True
    ):
        raise ValueError(
            f"{args.model_name} uses a non-differentiable official inference path; "
            f"choose TSA or GWN instead of {args.attack_method}."
        )
    loss_fn = nn.MSELoss()
    if not perform_attack:
        attacker = None
    elif args.attack_method == "GWN":
        attacker = GWNAttacker(model, loss_fn)
    elif args.attack_method == "FGSM":
        attacker = FGSMAttacker(model, loss_fn, epsilon=args.epsilon)
    elif args.attack_method == "PGD":
        attacker = PGDAttacker(model, loss_fn, epsilon=args.epsilon, alpha=args.pgd_alpha, steps=args.pgd_steps)
    else:
        sparse_class = TSAttacker if args.attack_method == "TSA" else FixedSupportAttacker
        support_options = {} if args.attack_method == "TSA" else {
            "support_policy": "random" if args.attack_method == "SparseRandom" else "tail",
            "support_seed": args.seed,
        }
        attacker = sparse_class(
            model, loss_fn, args.tau, args.epsilon,
            args.attack_max_iter, model.is_channel_independent,
            candidate_batch_size=args.tsa_candidate_batch_size,
            perturbation_mode=args.tsa_perturbation_mode,
            **support_options,
        )

    if is_llmtime:
        if hasattr(model.model, '_init_llm'):
            model.model._init_llm()

    observer = TSFMObserver(
        model, _resolve_target_layers(model, args.target_layers, max_depth=args.max_depth)
    ) if perform_attack else None
    layer_metrics = LayerMetricAccumulator()
    if args.resume:
        layer_metrics._values = state.get("layer_values", {})
    report = {}

    def current_summary():
        summary = {
            "final/clean_mse": clean_metrics.mse(),
            "final/clean_mae": clean_metrics.mae(),
            "final/adv_mse": adv_metrics.mse() if adv_metrics.n_elem else None,
            "final/adv_mae": adv_metrics.mae() if adv_metrics.n_elem else None,
            "final/degradation": (
                (adv_metrics.mse() - clean_metrics.mse())
                / max(clean_metrics.mse(), 1e-8)
                if adv_metrics.n_elem else None
            ),
            "best_validation_mse": training_summary["best_validation_mse"],
            "best_epoch": training_summary["best_epoch"],
            "evaluated_samples": processed_samples,
        }
        if selection_metrics is not None:
            summary["selection_samples"] = selection_metrics.num_samples
        return summary

    def persist(status: str):
        state = {
            "status": status,
            "signature": signature,
            "processed_samples": processed_samples,
            "clean_metrics": vars(clean_metrics),
            "adv_metrics": vars(adv_metrics),
            "selection_masks": selection_metrics.masks if selection_metrics else None,
            "layer_values": layer_metrics._values,
            "sample_records": sample_records,
            "training_summary": training_summary,
            "elapsed_seconds": elapsed_seconds + time.monotonic() - run_started,
        }
        _save_progress(progress_path, state)
        save_experiment_outputs(
            run_dir,
            args,
            current_summary(),
            layer_metrics.means(),
            selection_summary=selection_metrics,
            sample_records=sample_records,
        )

    print("\n=== Benchmark attack test started ===")
    run_started = time.monotonic()
    loader_cursor = 0
    pbar = tqdm(test_loader, desc="Attacking")
    for batch_idx, (batch_x, batch_y) in enumerate(pbar):
        if args.max_batches and batch_idx >= args.max_batches: 
            pbar.close()
            break
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        batch_indices = remaining_indices[loader_cursor:loader_cursor + batch_x.shape[0]]
        series_ids = [test_loader.dataset.dataset.valid_indices[i][0] for i in batch_indices]
        batch_scaler = scaler.for_series(series_ids)

        with torch.no_grad(): y_hat_clean = model(batch_x)

        if not perform_attack:
            batch_x_adv = None
            y_hat_adv = None
        elif sparse_attack:
            if isinstance(attacker, FixedSupportAttacker):
                w = attacker.attack(batch_x, y_hat_clean, sample_indices=batch_indices)
            else:
                w = attacker.attack(batch_x, y_hat_clean)
            if attacker.last_selected_mask is None:
                raise RuntimeError("TSA did not expose its final selection mask.")
            selection_metrics.update(attacker.last_selected_mask)
            batch_x_adv = attacker.apply_perturbation(batch_x, w).detach()
        else:
            adv_list = []
            for i in range(batch_x.shape[0]):
                w = attacker.attack(batch_x[i:i+1], y_hat_clean[i:i+1])
                adv_list.append(batch_x[i:i+1] * (1 + w))
            batch_x_adv = torch.cat(adv_list, dim=0).detach()
        
        if perform_attack:
            with torch.no_grad():
                report = observer.diagnose_divergence(batch_x, batch_x_adv)
                y_hat_adv = model(batch_x_adv)
            layer_metrics.update(report)

        y_real = batch_scaler.inverse_transform(batch_y)
        yc_real = batch_scaler.inverse_transform(y_hat_clean)
        clean_metrics.update(yc_real, y_real)
        ya_real = batch_scaler.inverse_transform(y_hat_adv) if y_hat_adv is not None else None
        if ya_real is not None:
            adv_metrics.update(ya_real, y_real)

        clean_per_sample = (yc_real - y_real).pow(2).flatten(1).mean(1)
        adv_per_sample = (
            (ya_real - y_real).pow(2).flatten(1).mean(1)
            if ya_real is not None else None
        )
        input_changes = (
            _perturbation_metrics(batch_x, batch_x_adv, batch_scaler)
            if batch_x_adv is not None else {}
        )
        for row, dataset_index in enumerate(batch_indices):
            record = {
                "dataset_index": dataset_index,
                "series_index": series_ids[row],
                "clean_mse": float(clean_per_sample[row].item()),
            }
            if adv_per_sample is not None:
                record["adv_mse"] = float(adv_per_sample[row].item())
                record["delta_mse"] = record["adv_mse"] - record["clean_mse"]
                record.update({key: values[row].item() for key, values in input_changes.items()})
                record["degradation"] = (
                    record["adv_mse"] - record["clean_mse"]
                ) / max(record["clean_mse"], 1e-8)
            if sparse_attack and perform_attack:
                record["query_count"] = int(attacker.last_query_counts[row].item())
                record["selection_history"] = [
                    torch.where(mask[row])[0].tolist()
                    for mask in attacker.last_selection_history
                ]
            sample_records.append(record)

        processed_samples += batch_x.shape[0]
        loader_cursor += batch_x.shape[0]
        clean_mse_val = float(clean_per_sample.mean().item())
        adv_mse_val = float(adv_per_sample.mean().item()) if adv_per_sample is not None else None

        if args.use_wandb:
            log_values = {"batch/clean_mse": clean_mse_val, "batch_idx": batch_idx}
            if adv_mse_val is not None:
                log_values.update({
                    "batch/adv_mse": adv_mse_val,
                    "batch/degradation_ratio": adv_mse_val / (clean_mse_val + 1e-8),
                })
            wandb.log(log_values)
        pbar.set_postfix({
            "MSE": f"{(adv_mse_val if adv_mse_val is not None else clean_mse_val):.4f}"
        })
        if args.checkpoint_every > 0 and (batch_idx + 1) % args.checkpoint_every == 0:
            persist("running")
        average_seconds = (elapsed_seconds + time.monotonic() - run_started) / processed_samples
        remaining = len(all_sample_indices) - processed_samples
        pbar.set_description(f"Attacking (ETA {average_seconds * remaining / 3600:.1f}h)")
        # print(f"  Progress: Batch {batch_idx+1}/{len(test_loader)}")

        torch.cuda.empty_cache()
        gc.collect()

    # Step 4: save and print the results.
    if clean_metrics.n_elem == 0:
        raise RuntimeError("No test samples were evaluated; check the split and --max_batches.")
    summary = current_summary()
    
    print("\n" + "="*30 + " SUMMARY " + "="*30)
    for k, v in summary.items():
        print(f"{k}: {v:.6f}" if isinstance(v, (int, float)) and v is not None else f"{k}: {v}")

    layer_summary = layer_metrics.means()
    if layer_summary:
        print("\n=== LAYER-WISE DIVERGENCE (all evaluated samples) ===")
        for layer, metrics in layer_summary.items():
            values = ", ".join(f"{name}={value:.6f}" for name, value in metrics.items())
            print(f"{layer}: {values}")

    save_experiment_outputs(
        run_dir, args, summary, layer_summary,
        selection_summary=selection_metrics,
        sample_records=sample_records,
    )
    _save_progress(progress_path, {
        "status": "completed",
        "signature": signature,
        "processed_samples": processed_samples,
        "clean_metrics": vars(clean_metrics),
        "adv_metrics": vars(adv_metrics),
        "selection_masks": selection_metrics.masks if selection_metrics else None,
        "layer_values": layer_metrics._values,
        "sample_records": sample_records,
        "training_summary": training_summary,
        "elapsed_seconds": elapsed_seconds + time.monotonic() - run_started,
    })
    print(f"\n💾 Experiment artifacts saved to: {run_dir}")

    if args.plot_results and perform_attack:
        try:
            from visualizer import plot_time_series_comparison, plot_layer_wise_divergence
        except ImportError:
            import sys
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))
            from visualizer import plot_time_series_comparison, plot_layer_wise_divergence

        print(f"\n📊 Generating evaluation plots in directory: {args.plot_dir}...")
        os.makedirs(args.plot_dir, exist_ok=True)

        # Plot time series comparison for the last processed sample
        x_c_sample = batch_x[0].cpu().numpy()
        x_a_sample = batch_x_adv[0].cpu().numpy()
        y_t_sample = y_real[0].cpu().numpy()
        y_c_sample = yc_real[0].cpu().numpy()
        y_a_sample = ya_real[0].cpu().numpy()

        plot_time_series_comparison(
            x_clean=x_c_sample,
            x_adv=x_a_sample,
            y_true=y_t_sample,
            y_clean=y_c_sample,
            y_adv=y_a_sample,
            channel_idx=0,
            title=f"{args.model_name} - {args.attack_method} Attack & Prediction Comparison",
            save_path=os.path.join(args.plot_dir, f"{args.model_name}_{args.attack_method}_ts_comparison.png")
        )

        # Plot layer-wise divergence diagnostic report
        if report:
            plot_layer_wise_divergence(
                layer_metrics=report,
                title=f"{args.model_name} - Layer-wise Observer Divergence ({args.attack_method})",
                save_path=os.path.join(args.plot_dir, f"{args.model_name}_{args.attack_method}_layer_divergence.png")
            )

    if args.use_wandb:
        wandb.log({key: value for key, value in summary.items() if value is not None})
        # Include layer diagnostics in the W&B table as well.
        obs_table = wandb.Table(columns=["Layer", "Divergence_MSE", "Cos_Dist", "Norm_Ratio", "L_inf"])
        for layer, metrics in layer_summary.items():
            obs_table.add_data(
                layer, 
                metrics["mse"],
                metrics["cos_dist"],
                metrics.get("norm_ratio", 0),
                metrics.get("l_inf", 0)
            )
        wandb.log({"diagnostics/layer_impact": obs_table})
        wandb.finish()

if __name__ == "__main__":
    main()
