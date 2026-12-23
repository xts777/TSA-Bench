import os
import sys
import unittest

import torch
from torch import nn


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from attacker import TSAttacker, FixedSupportAttacker


class TinyForecastModel(nn.Module):
    def forward(self, x):
        weighted = x * torch.arange(
            1, x.shape[1] + 1, device=x.device, dtype=x.dtype
        ).view(1, -1, 1)
        return torch.stack(
            (weighted.sum(dim=1), weighted.square().mean(dim=1)), dim=1
        )


class CountingForecastModel(TinyForecastModel):
    def __init__(self):
        super().__init__()
        self.forward_calls = 0

    def forward(self, x):
        self.forward_calls += 1
        return super().forward(x)


class InteractionForecastModel(nn.Module):
    def forward(self, x):
        attack_level = x[:, :, 0] - 1
        output = (
            attack_level[:, 0]
            + attack_level[:, 1]
            - 1.8 * attack_level[:, 0] * attack_level[:, 1]
            + 0.8 * attack_level[:, 2]
        )
        return output.view(-1, 1, 1)


class TestTSABatching(unittest.TestCase):
    def test_additive_mode_accepts_per_feature_epsilon(self):
        x = torch.arange(1., 37.).reshape(3, 6, 2)
        model = TinyForecastModel().eval()
        attacker = TSAttacker(
            model, nn.MSELoss(), tau=2, epsilon=torch.tensor([0.02, 0.08]),
            max_iter=3, candidate_batch_size=2, perturbation_mode="additive",
        )

        perturbation = attacker.attack(x, model(x))
        actual_delta = attacker.apply_perturbation(x, perturbation) - x

        self.assertLessEqual(actual_delta[..., 0].abs().max().item(), 0.02 + 3e-6)
        self.assertLessEqual(actual_delta[..., 1].abs().max().item(), 0.08 + 3e-6)
        self.assertEqual(attacker.last_selected_mask.sum(dim=1).tolist(), [2, 2, 2])

    def test_additive_mode_rejects_wrong_featurewise_epsilon_shape(self):
        attacker = TSAttacker(
            TinyForecastModel(), nn.MSELoss(), tau=1,
            epsilon=torch.tensor([0.1, 0.2, 0.3]), max_iter=1,
            perturbation_mode="additive",
        )
        with self.assertRaisesRegex(ValueError, "one value per input feature"):
            attacker.attack(torch.ones(1, 4, 2), torch.ones(1, 2, 1))

    def test_additive_mode_enforces_standardized_linf_budget_on_selected_times(self):
        x = torch.arange(1., 37.).reshape(3, 6, 2)
        model = TinyForecastModel().eval()
        attacker = TSAttacker(
            model, nn.MSELoss(), tau=2, epsilon=0.1, max_iter=3,
            candidate_batch_size=2, perturbation_mode="additive",
        )

        perturbation = attacker.attack(x, model(x))
        adversarial = attacker.apply_perturbation(x, perturbation)
        actual_delta = adversarial - x

        self.assertLessEqual(actual_delta.abs().max().item(), 0.1 + 1e-6)
        self.assertEqual(attacker.last_selected_mask.sum(dim=1).tolist(), [2, 2, 2])
        unselected = ~attacker.last_selected_mask.unsqueeze(-1).expand_as(actual_delta)
        self.assertEqual(actual_delta.masked_select(unselected).count_nonzero().item(), 0)
        torch.testing.assert_close(actual_delta, perturbation)

    def test_relative_mode_remains_the_default_application(self):
        x = torch.tensor([[[0., -2.], [3., 4.]]])
        perturbation = torch.tensor([[[0.1, -0.1], [0., 0.1]]])
        attacker = TSAttacker(
            TinyForecastModel(), nn.MSELoss(), tau=1, epsilon=0.1, max_iter=1,
        )

        self.assertEqual(attacker.perturbation_mode, "relative")
        torch.testing.assert_close(
            attacker.apply_perturbation(x, perturbation), x * (1 + perturbation)
        )

    def test_random_support_invariant_to_batch_and_global_rng(self):
        x = torch.arange(1., 37.).reshape(3, 6, 2)
        model = TinyForecastModel()
        attacker = FixedSupportAttacker(model, nn.MSELoss(), 2, .1, 20,
                                        support_policy="random", support_seed=2026)
        full = attacker.attack(x, model(x), sample_indices=[17, 3, 81])
        torch.rand(100)
        split = torch.cat([attacker.attack(x[i:i+1], model(x[i:i+1]), sample_indices=[index])
                           for i, index in enumerate([17, 3, 81])])
        torch.testing.assert_close(full, split)

    def test_fixed_support_controls_match_directions_and_count_queries(self):
        x = torch.arange(1., 25.).reshape(2, 6, 2)
        model = TinyForecastModel().eval()
        target = model(x)
        for policy in ("random", "tail"):
            torch.manual_seed(42)
            attacker = FixedSupportAttacker(
                model, nn.MSELoss(), tau=2, epsilon=.1, max_iter=20,
                candidate_batch_size=2, support_policy=policy,
            )
            w = attacker.attack(x, target)
            self.assertEqual(attacker.last_selected_mask.sum(1).tolist(), [2, 2])
            self.assertEqual(attacker.last_query_counts.tolist(), [12, 12])
            directions = attacker._precompute_perturbations(x, target)
            torch.testing.assert_close(w, directions * attacker.last_selected_mask.unsqueeze(-1))
            if policy == "tail":
                self.assertTrue(attacker.last_selected_mask[:, -2:].all())
            else:
                torch.manual_seed(42)
                torch.testing.assert_close(w, attacker.attack(x, target))

    def test_fixed_temporal_regions_select_matching_contiguous_support(self):
        x = torch.ones(1, 10, 2)
        model = TinyForecastModel().eval()
        target = model(x)
        expected = {
            "early": list(range(3)),
            "middle": [3, 4, 5],
            "recent": [7, 8, 9],
            "tail": [7, 8, 9],
        }
        for policy, indices in expected.items():
            attacker = FixedSupportAttacker(
                model, nn.MSELoss(), tau=3, epsilon=.1, max_iter=20,
                perturbation_mode="additive", support_policy=policy,
            )
            perturbation = attacker.attack(x, target, sample_indices=[42])
            self.assertEqual(
                torch.where(attacker.last_selected_mask[0])[0].tolist(), indices
            )
            self.assertEqual(attacker.last_selected_mask.sum().item(), 3)
            self.assertLessEqual(perturbation.abs().max().item(), .1 + 1e-6)

    def test_fixed_support_zero_budget(self):
        x = torch.ones(2, 4, 3)
        model = TinyForecastModel()
        attacker = FixedSupportAttacker(model, nn.MSELoss(), 0, .1, 20, support_policy="tail")
        self.assertEqual(attacker.attack(x, model(x)).count_nonzero().item(), 0)
        self.assertEqual(attacker.last_query_counts.sum().item(), 0)

    def test_batched_attack_matches_independent_serial_attacks(self):
        torch.manual_seed(7)
        model = TinyForecastModel().eval()
        x = torch.randn(4, 6, 3)
        y_hat = model(x)
        attacker = TSAttacker(
            model,
            nn.MSELoss(),
            tau=2,
            epsilon=0.1,
            max_iter=3,
            candidate_batch_size=2,
        )

        batched = attacker.attack(x, y_hat)
        batched_selection = attacker.last_selected_mask.clone()
        serial = torch.cat([
            attacker._serial_instance_attack(x[i:i + 1], y_hat[i:i + 1])
            for i in range(x.shape[0])
        ])

        torch.testing.assert_close(batched, serial)
        torch.testing.assert_close(batched_selection, batched.ne(0).any(dim=2))

    def test_cached_attack_reduces_forward_calls_without_changing_result(self):
        torch.manual_seed(19)
        x = torch.randn(1, 8, 2)

        reference_model = CountingForecastModel().eval()
        target = reference_model(x)
        reference = TSAttacker(
            reference_model, nn.MSELoss(), tau=3, epsilon=0.1, max_iter=5,
            candidate_batch_size=4,
        )._serial_instance_attack(x, target)
        reference_calls = reference_model.forward_calls - 1

        optimized_model = CountingForecastModel().eval()
        optimized_target = optimized_model(x)
        optimized_attacker = TSAttacker(
            optimized_model, nn.MSELoss(), tau=3, epsilon=0.1, max_iter=5,
            candidate_batch_size=4,
        )
        optimized = optimized_attacker.attack(x, optimized_target)
        optimized_calls = optimized_model.forward_calls - 1

        torch.testing.assert_close(optimized, reference)
        self.assertLess(optimized_calls, reference_calls)
        self.assertEqual(optimized_attacker.last_query_counts.tolist(), [64])
        self.assertEqual(len(optimized_attacker.last_selection_history), 5)

    def test_candidate_chunk_size_does_not_change_result(self):
        torch.manual_seed(11)
        model = TinyForecastModel().eval()
        x = torch.randn(3, 7, 2)
        y_hat = model(x)

        small_chunks = TSAttacker(
            model, nn.MSELoss(), tau=3, epsilon=0.2, max_iter=3,
            candidate_batch_size=1,
        ).attack(x, y_hat)
        large_chunks = TSAttacker(
            model, nn.MSELoss(), tau=3, epsilon=0.2, max_iter=3,
            candidate_batch_size=7,
        ).attack(x, y_hat)

        torch.testing.assert_close(small_chunks, large_chunks)

    def test_backward_pruning_preserves_the_best_remaining_combination(self):
        model = InteractionForecastModel().eval()
        attacker = TSAttacker(
            model, nn.MSELoss(), tau=2, epsilon=0.1, max_iter=3,
            candidate_batch_size=2,
        )
        x = torch.ones(2, 3, 1)
        target = torch.zeros(2, 1, 1)
        selected_w = torch.ones_like(x)

        removal_losses = attacker._leave_one_out_losses(x, target, selected_w)

        # Removing index 0 (or the symmetric index 1) leaves a stronger
        # interacting pair than removing index 2. A singleton ranking would
        # instead discard index 2, whose individual score is the weakest.
        self.assertEqual(removal_losses.argmax(dim=1).tolist(), [0, 0])
        self.assertGreater(removal_losses[0, 0], removal_losses[0, 2])


if __name__ == "__main__":
    unittest.main()
