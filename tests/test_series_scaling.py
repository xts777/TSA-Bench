import sys
import tempfile
import unittest
import json
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import SeriesStandardScaler, get_dataloader_and_scaler


class SeriesScalingTests(unittest.TestCase):
    def test_series_manifest_loads_crops_without_materializing_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_dir = root / "raw"
            fit_dir = root / "fit"
            raw_dir.mkdir()
            fit_dir.mkdir()
            raw = np.arange(80, dtype=float).reshape(40, 2)
            fit = raw * 2
            np.save(raw_dir / "17.npy", raw)
            np.save(fit_dir / "0.npy", fit)
            manifest_path = root / "heldout.json"
            manifest_path.write_text(json.dumps({
                "root": "raw",
                "series": [{"path": "17.npy", "start": 5, "stop": 35}],
            }))

            loader, scaler = get_dataloader_and_scaler(
                str(manifest_path), 2, 2, 1, scaler_fit_path=str(fit_dir),
            )

            self.assertEqual(
                loader.dataset.valid_indices,
                [(0, start) for start in range(22, 27)],
            )
            expected = (raw[27:29] - scaler.mean) / scaler.std
            np.testing.assert_allclose(loader.dataset[0][0].numpy(), expected, rtol=1e-6)

    def test_series_manifest_rejects_paths_outside_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "raw").mkdir()
            manifest_path = root / "heldout.json"
            manifest_path.write_text(json.dumps({
                "root": "raw",
                "series": [{"path": "../outside.npy", "start": 0, "stop": 10}],
            }))
            with self.assertRaisesRegex(ValueError, "escapes its root"):
                get_dataloader_and_scaler(str(manifest_path), 2, 2, 1)

    def test_series_manifest_rejects_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_dir = root / "raw"
            raw_dir.mkdir()
            values = np.ones((20, 1))
            values[10, 0] = np.nan
            np.save(raw_dir / "17.npy", values)
            manifest_path = root / "heldout.json"
            manifest_path.write_text(json.dumps({
                "root": "raw",
                "series": [{"path": "17.npy", "start": 0, "stop": 20}],
            }))
            with self.assertRaisesRegex(ValueError, "Non-finite values"):
                get_dataloader_and_scaler(str(manifest_path), 2, 2, 1)

    def test_shared_scaler_can_be_fit_on_separate_training_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fit_dir = root / "fit"
            eval_dir = root / "eval"
            fit_dir.mkdir()
            eval_dir.mkdir()
            fit_series = np.arange(200, dtype=float).reshape(100, 2)
            eval_series = fit_series + np.array([1000.0, -500.0])
            np.save(fit_dir / "0.npy", fit_series)
            np.save(eval_dir / "0.npy", eval_series)

            loader, scaler = get_dataloader_and_scaler(
                str(eval_dir), 8, 2, 2, scaler_fit_path=str(fit_dir),
            )

            np.testing.assert_allclose(scaler.mean, fit_series[:70].mean(axis=0))
            np.testing.assert_allclose(scaler.std, fit_series[:70].std(axis=0) + 1e-5)
            series_id, start = loader.dataset.valid_indices[0]
            self.assertEqual(series_id, 0)
            np.testing.assert_allclose(
                loader.dataset[0][0].numpy(),
                (eval_series[start:start + 8] - scaler.mean) / scaler.std,
                rtol=1e-6,
            )

    def test_external_scaler_fit_rejects_series_scaling(self):
        with tempfile.TemporaryDirectory() as directory:
            fit_dir = Path(directory) / "fit"
            eval_dir = Path(directory) / "eval"
            fit_dir.mkdir()
            eval_dir.mkdir()
            values = np.ones((100, 2))
            np.save(fit_dir / "0.npy", values)
            np.save(eval_dir / "0.npy", values)
            with self.assertRaisesRegex(ValueError, "shared scaling"):
                get_dataloader_and_scaler(
                    str(eval_dir), 8, 2, 2, scaling="series",
                    scaler_fit_path=str(fit_dir),
                )

    def test_train_only_fit_and_mixed_series_inverse(self):
        with tempfile.TemporaryDirectory() as directory:
            original = []
            for i in range(2):
                data = np.arange(200, dtype=float).reshape(100, 2) * (i + 1) + i * 10000
                data[70:] += 50000  # Must not affect fitted train statistics.
                original.append(data)
                np.save(Path(directory) / f"{i}.npy", data)
            loader, scaler = get_dataloader_and_scaler(directory, 8, 2, 2, scaling="series")
            self.assertIsInstance(scaler, SeriesStandardScaler)
            np.testing.assert_allclose(scaler.mean, [data[:70].mean(0) for data in original])
            np.testing.assert_allclose(scaler.std, [data[:70].std(0) + 1e-5 for data in original])
            ids = [0, len(loader.dataset) - 1]
            batch = torch.stack([loader.dataset[i][0] for i in ids])
            series = [loader.dataset.valid_indices[i][0] for i in ids]
            self.assertEqual(series, [0, 1])
            recovered = scaler.for_series(series).inverse_transform(batch)
            for row, index in enumerate(ids):
                source, start = loader.dataset.valid_indices[index]
                np.testing.assert_allclose(recovered[row], original[source][start:start+8], rtol=1e-6)
            with self.assertRaisesRegex(ValueError, "for_series"):
                scaler.inverse_transform(batch)
            _, default = get_dataloader_and_scaler(directory, 8, 2, 2)
            _, shared = get_dataloader_and_scaler(directory, 8, 2, 2, scaling="shared")
            np.testing.assert_array_equal(default.mean, shared.mean)


if __name__ == "__main__":
    unittest.main()
