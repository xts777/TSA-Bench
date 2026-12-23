from contextlib import contextmanager

import torch
import torch.nn.functional as F
import numpy as np
from abc import ABC, abstractmethod

# ==============================================
# Base Class for Attacker Module
# ==============================================
class BaseAttacker(ABC):
    """
    Abstract Base Class for all attack algorithm aiming time series 
    """
    def __init__(self, model, loss_fn):
        self.model = model
        self.loss_fn = loss_fn
        
    def _validate_input(self, x):
        """input dim safety checker"""
        assert isinstance(x, torch.Tensor), "input 'x' must be a Pytorch Tensor"
        assert x.ndim == 3, f"Input 'x' must be 3D (Batch, Length Feature), got {x.shape}"
        
    @abstractmethod
    def attack(self, x, y_hat=None):
        """
        return: perturbation matrix
        """
        pass

# ==============================================
# Subclass realizing attack algorithm
# ==============================================
class GWNAttacker(BaseAttacker):
    """
    Guassian White Noise - using for Baseline
    """
    def __init__(self, model, loss_fn, scale=0.05):
        super().__init__(model, loss_fn)
        self.scale = scale
    
    def attack(self, x, y_hat=None):
        self._validate_input(x)
        w = torch.randn_like(x) * self.scale
        return w

class FGSMAttacker(BaseAttacker):
    """
    Fast Gradient Sign Method (FGSM) for Time Series.
    White-box single-step gradient attack.
    """
    def __init__(self, model, loss_fn, epsilon=0.1):
        super().__init__(model, loss_fn)
        self.epsilon = epsilon

    def attack(self, x, y_hat=None):
        self._validate_input(x)
        
        # Add infinitesimal noise to break exact equality (pred == y_hat) when evaluating clean input
        x_init = x.clone().detach()
        x_req = (x_init + 1e-4 * torch.randn_like(x_init)).requires_grad_(True)
        pred = self.model(x_req)
        
        target = y_hat if y_hat is not None else pred.detach()
        loss = self.loss_fn(pred, target)
        
        self.model.zero_grad()
        loss.backward()
        
        grad = x_req.grad.data
        grad_sign = torch.sign(grad)
        
        # Handle exact zero gradient elements
        zero_mask = (grad_sign == 0)
        if zero_mask.any():
            grad_sign[zero_mask] = torch.sign(torch.randn_like(grad[zero_mask]))
            # If sign is still 0 (rare), set to +1
            grad_sign[grad_sign == 0] = 1.0
        
        delta = self.epsilon * grad_sign
        
        # Convert absolute delta to relative perturbation matrix w so x * (1 + w) == x + delta
        w = torch.where(x.abs() > 1e-6, delta / x, torch.zeros_like(x))
        return w.detach()

class PGDAttacker(BaseAttacker):
    """
    Projected Gradient Descent (PGD) for Time Series.
    Iterative white-box attack with L_inf norm constraint.
    """
    def __init__(self, model, loss_fn, epsilon=0.1, alpha=0.02, steps=10, random_start=True):
        super().__init__(model, loss_fn)
        self.epsilon = epsilon
        self.alpha = alpha
        self.steps = steps
        self.random_start = random_start

    def attack(self, x, y_hat=None):
        self._validate_input(x)
        
        if self.random_start:
            delta = torch.empty_like(x).uniform_(-self.epsilon, self.epsilon)
        else:
            delta = torch.zeros_like(x)
            
        delta.requires_grad_(True)
        
        for _ in range(self.steps):
            x_adv = x + delta
            pred = self.model(x_adv)
            
            target = y_hat if y_hat is not None else pred.detach()
            loss = self.loss_fn(pred, target)
            
            if delta.grad is not None:
                delta.grad.zero_()
            loss.backward()
            
            with torch.no_grad():
                grad = delta.grad.data
                delta.data = delta.data + self.alpha * torch.sign(grad)
                # Project back into the L_inf epsilon ball
                delta.data = torch.clamp(delta.data, -self.epsilon, self.epsilon)
            
            delta.requires_grad_(True)
            
        delta_final = delta.detach()
        w = torch.where(x.abs() > 1e-6, delta_final / x, torch.zeros_like(x))
        return w.detach()
    
class TSAttacker(BaseAttacker):
    """
    Time-sparse black-box attack with relative or additive perturbations.
    Epsilon may be scalar or one value per input feature.
    """
    def __init__(
        self,
        model,
        loss_fn,
        tau,
        epsilon,
        max_iter,
        is_channel_independent=False,
        candidate_batch_size=16,
        perturbation_mode="relative",
    ):
        super().__init__(model, loss_fn)
        self.tau = tau
        self.epsilon = epsilon # a coef to regulate the range
        self.max_iter = max_iter
        self.is_ci = is_channel_independent
        self.candidate_batch_size = candidate_batch_size
        self.perturbation_mode = perturbation_mode
        self.last_selected_mask = None
        self.last_query_counts = None
        self.last_selection_history = None

        if self.tau < 0:
            raise ValueError("tau must be non-negative")
        if self.max_iter < 0:
            raise ValueError("max_iter must be non-negative")
        if self.candidate_batch_size <= 0:
            raise ValueError("candidate_batch_size must be positive")
        if self.perturbation_mode not in {"relative", "additive"}:
            raise ValueError("perturbation_mode must be relative or additive")

    def apply_perturbation(self, x, perturbation):
        """Apply relative multipliers (legacy) or additive input deltas."""
        if self.perturbation_mode == "relative":
            return x * (1 + perturbation)
        return x + perturbation

    def _epsilon_for_features(self, x):
        epsilon = torch.as_tensor(self.epsilon, device=x.device, dtype=x.dtype)
        if not torch.isfinite(epsilon).all() or (epsilon < 0).any():
            raise ValueError("epsilon must contain finite non-negative values")
        if epsilon.ndim == 0:
            return epsilon
        if epsilon.ndim == 1 and epsilon.numel() == x.shape[-1]:
            return epsilon
        raise ValueError("epsilon must be scalar or have one value per input feature")

    def _probe_input(self, x, target_idx, amount):
        probe = x.clone()
        if self.perturbation_mode == "relative":
            probe[:, target_idx, :] *= 1 + amount
        else:
            probe[:, target_idx, :] += amount
        return probe

    @torch.no_grad()    
    def _zero_order_gradient_estimation(self, x, y_hat, target_idx, delta=1e-3):
        """internal method for calculating pseudo gradient"""
        # searching for the plus side
        x_pos = self._probe_input(x, target_idx, delta)
        loss_pos = self.loss_fn(self.model(x_pos), y_hat)
        if isinstance(loss_pos, torch.Tensor) and loss_pos.ndim > 0:
            loss_pos = loss_pos.mean()
        
        # searching for the minus side
        x_neg = self._probe_input(x, target_idx, -delta)
        loss_neg = self.loss_fn(self.model(x_neg), y_hat)
        if isinstance(loss_neg, torch.Tensor) and loss_neg.ndim > 0:
            loss_neg = loss_neg.mean()
        
        # calculate gradient and generate perturbation (this method is only for B = 1)
        grad_estimate = (loss_pos - loss_neg) / (2 * delta)
        perturbation = self._epsilon_for_features(x) * torch.sign(grad_estimate)
        # Return shape (1, F) so caller can assign into w[:, t, :].
        return perturbation.reshape(1, -1).expand(1, x.shape[2])
    
    def attack(self, x, y_hat):
        self._validate_input(x)
        self.last_selected_mask = None
        self.last_query_counts = torch.zeros(
            x.shape[0], dtype=torch.int64, device=x.device
        )
        self.last_selection_history = []
        # Use the same vectorized implementation even for a single sample.
        # The serial implementation is retained as a reference for regression tests.
        return self._batched_parallel_attack(x, y_hat)
    
    @torch.no_grad()
    def _serial_instance_attack(self, x, y_hat):
        """
        TSA for 1 series
        """
        seq_len = x.shape[1]
        w = torch.zeros_like(x) # the returning matrix (final perturbation)
        S = set() # set which contains candidate points to be attacked
        
        for iteration in range(self.max_iter):
            best_new_idx = -1 # searching from 0 -> seq_len
            max_loss_increase = -float("inf") # set using minimum loss
            
            # find the best time step (Candidate)
            for j in range(seq_len):
                if j in S: continue
                    
                temp_w = w.clone()
                j_perturb = self._zero_order_gradient_estimation(x, y_hat, j)
                temp_w[:, j, :] = j_perturb

                x_adv_test = self.apply_perturbation(x, temp_w)
                current_loss = self.loss_fn(self.model(x_adv_test), y_hat).item()

                if current_loss > max_loss_increase:
                    max_loss_increase = current_loss
                    best_new_idx = j
            
            if best_new_idx != -1:
                S.add(best_new_idx)
                
            # update all perturbation in the set S
            for idx in S:
                w[:, idx, :] = self._zero_order_gradient_estimation(x, y_hat, idx)
            
            # Backward pruning preserves interactions between selected time
            # steps: remove the point whose absence leaves the strongest set.
            while len(S) > self.tau:
                best_removed_idx = -1
                best_remaining_loss = -float("inf")
                for idx in sorted(S):
                    temp_w = w.clone()
                    temp_w[:, idx, :] = 0
                    remaining_loss = self.loss_fn(
                        self.model(self.apply_perturbation(x, temp_w)), y_hat
                    ).item()
                    if remaining_loss > best_remaining_loss:
                        best_remaining_loss = remaining_loss
                        best_removed_idx = idx

                S.remove(best_removed_idx)
                w[:, best_removed_idx, :] = 0
            
            # reset candidate time steps not be choiced
            mask = torch.zeros_like(w)
            for idx in S:
                mask[:, idx, :] = 1
            w = w * mask

        selected = torch.zeros(1, seq_len, dtype=torch.bool, device=x.device)
        if S:
            selected[0, list(S)] = True
        self.last_selected_mask = selected.detach().clone()
        return w.detach()
    
    def _per_sample_loss(self, prediction, target):
        """Return one loss per input while preserving the configured criterion."""
        if isinstance(self.loss_fn, torch.nn.MSELoss):
            return F.mse_loss(prediction, target, reduction="none").flatten(1).mean(1)

        return torch.stack([
            self.loss_fn(prediction[i:i + 1], target[i:i + 1]).mean()
            for i in range(prediction.shape[0])
        ])

    @torch.no_grad()
    def _estimate_perturbation_chunk(self, x, y_hat, candidate_indices):
        """Estimate fixed zero-order perturbations for a chunk of time steps."""
        batch_size, seq_len, num_features = x.shape
        num_candidates = candidate_indices.numel()
        self.last_query_counts += 2 * num_candidates
        expanded_shape = (batch_size, num_candidates, seq_len, num_features)

        x_expanded = x[:, None].expand(expanded_shape).reshape(-1, seq_len, num_features)
        target_expanded = y_hat[:, None].expand(
            batch_size, num_candidates, *y_hat.shape[1:]
        ).reshape(-1, *y_hat.shape[1:])
        flat_candidates = candidate_indices.repeat(batch_size)
        flat_rows = torch.arange(
            batch_size * num_candidates, device=x.device
        )

        x_pos = x_expanded.clone()
        x_neg = x_expanded.clone()
        if self.perturbation_mode == "relative":
            x_pos[flat_rows, flat_candidates, :] *= 1 + 1e-3
            x_neg[flat_rows, flat_candidates, :] *= 1 - 1e-3
        else:
            x_pos[flat_rows, flat_candidates, :] += 1e-3
            x_neg[flat_rows, flat_candidates, :] -= 1e-3

        loss_pos = self._per_sample_loss(self.model(x_pos), target_expanded)
        loss_neg = self._per_sample_loss(self.model(x_neg), target_expanded)
        gradient_sign = torch.sign((loss_pos - loss_neg) / (2e-3))
        epsilon = self._epsilon_for_features(x)
        if epsilon.ndim == 1:
            epsilon = epsilon.view(1, 1, num_features)
        return (
            epsilon * gradient_sign.reshape(batch_size, num_candidates, 1)
        ).expand(-1, -1, num_features)

    @torch.no_grad()
    def _precompute_perturbations(self, x, y_hat):
        """Compute each time step's perturbation once; it is iteration-invariant."""
        batch_size, seq_len, num_features = x.shape
        perturbations = torch.empty(
            batch_size, seq_len, num_features, device=x.device, dtype=x.dtype
        )
        for start in range(0, seq_len, self.candidate_batch_size):
            indices = torch.arange(
                start,
                min(start + self.candidate_batch_size, seq_len),
                device=x.device,
            )
            perturbations[:, indices, :] = self._estimate_perturbation_chunk(
                x, y_hat, indices
            )
        return perturbations

    @torch.no_grad()
    def _evaluate_candidate_chunk(
        self, x, y_hat, w, candidate_indices, perturbations
    ):
        """Evaluate a shared chunk using precomputed perturbation directions."""
        batch_size, seq_len, num_features = x.shape
        num_candidates = candidate_indices.numel()
        self.last_query_counts += num_candidates
        expanded_shape = (batch_size, num_candidates, seq_len, num_features)
        target_expanded = y_hat[:, None].expand(
            batch_size, num_candidates, *y_hat.shape[1:]
        ).reshape(-1, *y_hat.shape[1:])

        candidate_w = w[:, None].expand(expanded_shape).clone()
        batch_rows = torch.arange(batch_size, device=x.device)[:, None]
        candidate_cols = torch.arange(num_candidates, device=x.device)[None, :]
        candidate_w[batch_rows, candidate_cols, candidate_indices[None, :], :] = perturbations
        x_adv = self.apply_perturbation(x[:, None], candidate_w).reshape(
            -1, seq_len, num_features
        )
        candidate_losses = self._per_sample_loss(
            self.model(x_adv), target_expanded
        ).reshape(batch_size, num_candidates)
        return candidate_losses

    @torch.no_grad()
    def _leave_one_out_losses(self, x, y_hat, w, selected=None):
        """Score leave-one-out variants in chunks, optionally only for selected steps."""
        batch_size, seq_len, num_features = x.shape
        losses = torch.full(
            (batch_size, seq_len),
            -float("inf"),
            device=x.device,
            dtype=x.dtype,
        )

        if selected is None:
            row_indices = torch.arange(batch_size, device=x.device).repeat_interleave(seq_len)
            time_indices = torch.arange(seq_len, device=x.device).repeat(batch_size)
        else:
            row_indices, time_indices = selected.nonzero(as_tuple=True)

        # Match candidate-evaluation memory scale: at most B * candidate_batch_size variants.
        pair_chunk_size = max(1, batch_size * self.candidate_batch_size)
        for start in range(0, row_indices.numel(), pair_chunk_size):
            rows = row_indices[start:start + pair_chunk_size]
            times = time_indices[start:start + pair_chunk_size]
            if self.last_query_counts is not None:
                self.last_query_counts += torch.bincount(
                    rows, minlength=batch_size
                )
            candidate_w = w[rows].clone()
            variant_rows = torch.arange(rows.numel(), device=x.device)
            candidate_w[variant_rows, times, :] = 0
            x_adv = self.apply_perturbation(x[rows], candidate_w)
            losses[rows, times] = self._per_sample_loss(
                self.model(x_adv), y_hat[rows]
            )

        return losses

    @torch.no_grad()
    def _batched_parallel_attack(self, x, y_hat):
        """Run independent TSA searches for a batch using chunked candidates."""
        batch_size, seq_len, num_features = x.shape
        w = torch.zeros_like(x)
        selected = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=x.device)
        batch_rows = torch.arange(batch_size, device=x.device)
        if self.max_iter == 0:
            self.last_selected_mask = selected
            return w
        perturbations = self._precompute_perturbations(x, y_hat)

        for _ in range(self.max_iter):
            candidate_losses = torch.empty(
                batch_size, seq_len, device=x.device, dtype=x.dtype
            )
            for start in range(0, seq_len, self.candidate_batch_size):
                indices = torch.arange(
                    start,
                    min(start + self.candidate_batch_size, seq_len),
                    device=x.device,
                )
                chunk_losses = self._evaluate_candidate_chunk(
                    x, y_hat, w, indices, perturbations[:, indices, :]
                )
                candidate_losses[:, indices] = chunk_losses

            candidate_losses.masked_fill_(selected, -float("inf"))
            best_indices = candidate_losses.argmax(dim=1)
            has_candidate = (~selected).any(dim=1)
            valid_rows = batch_rows[has_candidate]
            valid_indices = best_indices[has_candidate]
            selected[valid_rows, valid_indices] = True
            w[valid_rows, valid_indices, :] = perturbations[valid_rows, valid_indices, :]

            over_limit = selected.sum(dim=1) > self.tau
            while over_limit.any():
                removal_losses = self._leave_one_out_losses(
                    x, y_hat, w, selected=selected
                )
                removal_losses.masked_fill_(~over_limit.unsqueeze(1), -float("inf"))
                removed_indices = removal_losses.argmax(dim=1)
                removed_rows = batch_rows[over_limit]
                removed_indices = removed_indices[over_limit]
                selected[removed_rows, removed_indices] = False
                w[removed_rows, removed_indices, :] = 0
                over_limit = selected.sum(dim=1) > self.tau

            w *= selected.unsqueeze(-1)
            self.last_selection_history.append(selected.detach().cpu().clone())
            if not has_candidate.any():
                break

        self.last_selected_mask = selected.detach().clone()
        return w.detach()
        
# ==============================================
# Observer class for layers in the model
# ==============================================
class FixedSupportAttacker(TSAttacker):
    """Sparse controls sharing TSA's clean-input finite-difference directions."""

    def __init__(self, *args, support_policy, support_seed=0, **kwargs):
        super().__init__(*args, **kwargs)
        if support_policy not in {"random", "early", "middle", "recent", "tail"}:
            raise ValueError(
                "support_policy must be random, early, middle, recent, or tail"
            )
        self.support_policy = support_policy
        self.support_seed = support_seed

    def attack(self, x, y_hat, sample_indices=None):
        self.sample_indices = list(range(x.shape[0])) if sample_indices is None else list(sample_indices)
        if len(self.sample_indices) != x.shape[0] or any(int(i) != i or i < 0 for i in self.sample_indices):
            raise ValueError("Provide one non-negative integer sample index per row.")
        return super().attack(x, y_hat)

    @torch.no_grad()
    def _batched_parallel_attack(self, x, y_hat):
        batch_size, length, _ = x.shape
        count = min(self.tau, self.max_iter, length)
        selected = torch.zeros(batch_size, length, dtype=torch.bool, device=x.device)
        if count:
            if self.support_policy in {"recent", "tail"}:
                selected[:, length - count:] = True
            elif self.support_policy == "early":
                selected[:, :count] = True
            elif self.support_policy == "middle":
                start = (length - count) // 2
                selected[:, start:start + count] = True
            else:
                indices = torch.stack([
                    torch.randperm(length, generator=torch.Generator().manual_seed(
                        (int(self.support_seed) + int(index)) % (2 ** 63 - 1)
                    ))[:count] for index in self.sample_indices
                ]).to(x.device)
                selected.scatter_(1, indices, True)
            # Full direction estimation matches TSA's cache; count its queries too.
            directions = self._precompute_perturbations(x, y_hat)
            w = directions * selected.unsqueeze(-1)
        else:
            w = torch.zeros_like(x)
        self.last_selected_mask = selected
        self.last_selection_history.append(selected.detach().cpu().clone())
        return w.detach()


class TSFMObserver:
    def __init__(self, model, target_layers: list):
        self.model = model
        self.target_layers = target_layers
        self.activations = {}
        self.hooks = []
        
    def _get_hook(self, layer_name):
        def hook(module, input, output):
            if isinstance(output, torch.Tensor):
                val = output
            elif hasattr(output, "__getitem__"):
                val = output[0]
            elif hasattr(output, "last_hidden_state"):
                val = output.last_hidden_state
            else:
                return  # Ignore unknown output types to prevent errors.

            # Save the value only if it is confirmed to be a tensor.
            if isinstance(val, torch.Tensor):
                self.activations[layer_name] = val.detach().clone()
                
        return hook
    
    def attach(self):
        self.activations.clear()
        for handle in self.hooks:
            handle.remove()
        self.hooks.clear()
        
        for name, module in self.model.named_modules():
            if name in self.target_layers:
                handle = module.register_forward_hook(self._get_hook(name))
                self.hooks.append(handle)
        
    def remove(self):
        for handle in self.hooks:
            handle.remove()
        self.hooks.clear()
        self.activations.clear()

    @torch.no_grad()
    def capture_activations(self, x):
        self.attach()
        try:
            self.model(x)
            return {name: value.clone() for name, value in self.activations.items()}
        finally:
            self.remove()

    @torch.no_grad()
    def forward_with_activation_patch(self, x, layer_name, replacement):
        """Run one inference pass while replacing a module's tensor output."""
        return self.forward_with_activation_patches(x, {layer_name: replacement})

    @torch.no_grad()
    def forward_with_activation_patches(self, x, replacements):
        """Replace several module outputs in the same inference pass."""
        modules = dict(self.model.named_modules())
        if not replacements:
            raise ValueError("At least one activation replacement is required")
        unknown = [name for name in replacements if name not in modules]
        if unknown:
            raise ValueError(f"Unknown layer(s): {unknown}")
        if any(not isinstance(value, torch.Tensor) for value in replacements.values()):
            raise TypeError("Every replacement must be a Tensor")

        self.remove()

        def make_patch(name, replacement):
            def patch_output(module, inputs, output):
                is_tuple = isinstance(output, tuple)
                is_list = isinstance(output, list)
                if is_tuple or is_list:
                    if not output or not isinstance(output[0], torch.Tensor):
                        raise TypeError(
                            f"Layer {name} must return a Tensor or a sequence starting with one"
                        )
                    value = output[0]
                elif isinstance(output, torch.Tensor):
                    value = output
                else:
                    raise TypeError(
                        f"Layer {name} returned unsupported type {type(output).__name__}"
                    )

                if value.shape != replacement.shape:
                    raise ValueError(
                        f"Replacement shape {tuple(replacement.shape)} does not match "
                        f"{name} output shape {tuple(value.shape)}"
                    )
                if value.device != replacement.device or value.dtype != replacement.dtype:
                    raise ValueError("Replacement must match the layer output device and dtype")
                if is_tuple:
                    return (replacement, *output[1:])
                if is_list:
                    return [replacement, *output[1:]]
                return replacement
            return patch_output

        handles = [
            modules[name].register_forward_hook(make_patch(name, replacement))
            for name, replacement in replacements.items()
        ]
        try:
            return self.model(x)
        finally:
            for handle in handles:
                handle.remove()

    @contextmanager
    def zero_activation(self, layer_name):
        """Temporarily zero a module's tensor output for every model forward."""
        modules = dict(self.model.named_modules())
        if layer_name not in modules:
            raise ValueError(f"Unknown layer: {layer_name}")

        def zero_output(_module, _inputs, output):
            is_sequence = isinstance(output, (tuple, list))
            if is_sequence:
                if not output or not isinstance(output[0], torch.Tensor):
                    raise TypeError(
                        f"Layer {layer_name} must return a Tensor or a sequence starting with one"
                    )
                value = output[0]
            elif isinstance(output, torch.Tensor):
                value = output
            else:
                raise TypeError(
                    f"Layer {layer_name} returned unsupported type {type(output).__name__}"
                )
            replacement = torch.zeros_like(value)
            if isinstance(output, tuple):
                return (replacement, *output[1:])
            if isinstance(output, list):
                return [replacement, *output[1:]]
            return replacement

        handle = modules[layer_name].register_forward_hook(zero_output)
        try:
            yield
        finally:
            handle.remove()

    def diagnose_divergence(self, x_clean, x_adv):
        clean_features = self.capture_activations(x_clean)
        adv_features = self.capture_activations(x_adv)

        divergence_report = {}
        # Iterate in the exact chronological order of execution captured during forward pass
        for layer in clean_features.keys():
            if layer not in adv_features:
                continue
            clean_tensor = clean_features[layer]
            adv_tensor = adv_features[layer]
            clean_flat = clean_tensor.flatten(start_dim=1)
            adv_flat = adv_tensor.flatten(start_dim=1)
            diff_flat = adv_flat - clean_flat

            mse_per_instance = diff_flat.pow(2).mean(dim=1)
            cos_sim = F.cosine_similarity(clean_flat, adv_flat, dim=1)
            cos_dist = 1.0 - cos_sim

            clean_norm = clean_flat.norm(p=2, dim=1)
            adv_norm = adv_flat.norm(p=2, dim=1)
            norm_ratio = adv_norm / (clean_norm + 1e-8)

            l_inf = diff_flat.abs().max(dim=1).values

            divergence_report[layer] = {
                "mse": mse_per_instance.cpu().numpy(),
                "cos_dist": cos_dist.cpu().numpy(),
                "norm_ratio": norm_ratio.cpu().numpy(),
                "l_inf": l_inf.cpu().numpy()
            }

        return divergence_report


class LayerMetricAccumulator:
    """Accumulate per-instance Observer metrics across every evaluated batch."""

    METRIC_NAMES = ("mse", "cos_dist", "norm_ratio", "l_inf")

    def __init__(self):
        self._values = {}

    def update(self, report):
        for layer, metrics in report.items():
            layer_values = self._values.setdefault(
                layer, {name: [] for name in self.METRIC_NAMES}
            )
            for name in self.METRIC_NAMES:
                if name not in metrics:
                    continue
                values = np.asarray(metrics[name], dtype=np.float64).reshape(-1)
                layer_values[name].append(values)

    def means(self):
        summary = {}
        for layer, metrics in self._values.items():
            summary[layer] = {}
            for name, chunks in metrics.items():
                if chunks:
                    summary[layer][name] = float(np.concatenate(chunks).mean())
        return summary

if __name__ == "__main__":
    import torch.nn as nn
    
    class MockTSFM(nn.Module):
        def __init__(self):
            super().__init__()
            self.patching_layer = nn.Linear(3, 16)
            self.attn_layer_1 = nn.Linear(16, 16)
            self.attn_layer_2 = nn.Linear(16, 16)
            self.head = nn.Linear(16, 3)

        def forward(self, x):
            x = F.relu(self.patching_layer(x))
            x = F.relu(self.attn_layer_1(x))
            x = F.relu(self.attn_layer_2(x))
            return self.head(x)
        
    target_model = MockTSFM()
    criterion = nn.MSELoss()
    
    # Sample one B=1 test example (Length=96, Feature=3).
    batch_x_clean = torch.randn(1, 96, 3) 
    
    # 2. Prepare the model layer names to monitor.
    layers_to_watch = ['patching_layer', 'attn_layer_1', 'attn_layer_2']
    observer = TSFMObserver(target_model, layers_to_watch)

    # 3. Instantiate the attack methods.
    attackers = [
        GWNAttacker(model=target_model, loss_fn=criterion, scale=0.05),
        TSAttacker(model=target_model, loss_fn=criterion, tau=9, epsilon=0.1, max_iter=5, is_channel_independent=False)
    ]

    # 4. Run the benchmark.
    print("=== Starting TSFM component-level robustness diagnostic test ===")
    with torch.no_grad():
        y_hat_clean = target_model(batch_x_clean)

    for attacker in attackers:
        print(f"\n>> Running attack: {attacker.__class__.__name__}")
        
        # Generate adversarial perturbations through the polymorphic interface.
        perturbation = attacker.attack(batch_x_clean, y_hat_clean)
        batch_x_adv = attacker.apply_perturbation(batch_x_clean, perturbation)
        
        # Call the observer to generate the divergence report.
        report = observer.diagnose_divergence(batch_x_clean, batch_x_adv)
        
        print("--- Component-level feature shift (MSE) ---")
        prev_mse = 0
        for i, (layer_name, metrics_dict) in enumerate(report.items()):
            # Extract the arrays from the dictionary.
            mse_array = metrics_dict["mse"]
            cos_dist_array = metrics_dict["cos_dist"]
            
            mean_mse = np.mean(mse_array)  # Compute the average shift.
            mean_cos = np.mean(cos_dist_array)  # Cosine distance is also available.
            
            # Differential analysis: determine whether the layer is a protective or redundant layer.
            delta = mean_mse - prev_mse
            status = ""
            if i > 0:
                if delta < 0:
                    status = "✅ Error decays (it may act as a robustness buffer)"
                elif abs(delta) < 1e-5:
                    status = "⚠️ Error stays flat (it may be a removable redundant layer)"
                else:
                    status = "❌ Error amplifies (a model weakness)"
            
            # Adding Cosine Distance makes the output look more paper-like.
            print(f"[{layer_name}] MSE: {mean_mse:.6f} | CosDist: {mean_cos:.6f} {status}")
            prev_mse = mean_mse
