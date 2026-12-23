# TSA-Bench

**Time Series Attack Benchmark** — a toolkit for comparing how input perturbations affect time-series forecasts and model activations.

**What happens to a forecast when you change only a few points in its input history?** TSA-Bench compares the original and perturbed forecasts, and shows where the model's internal activations differ.

TSA-Bench is the name of the toolkit. **Temporally Sparse Attack (TSA)**, selected with `--attack_method TSA`, is one of the methods it includes.

## What you get

- **Forecast accuracy:** compare clean and perturbed MSE and MAE against the same future values, in the original data units.
- **Layer diagnostics:** see how monitored activations change between the two runs. A large change does not by itself show that a layer caused the error.
- **Timestamp selection:** for TSA, inspect which input positions were changed and which were selected together.

```mermaid
flowchart LR
    Input[Input history] --> Clean[Clean model run]
    Input --> Changes[Modify input timestamps]
    Changes --> Perturbed[Perturbed model run]
    Clean --> Error[Forecast error vs. actual future]
    Perturbed --> Error
    Clean --> Layers[Compare layer activations]
    Perturbed --> Layers
```

## Setup

Install [uv](https://docs.astral.sh/uv/). The project uses Python 3.11 and a locked set of dependencies.

```sh
git clone https://github.com/xts777/TSA-Bench.git
cd TSA-Bench
uv sync --locked
uv run --locked python src/main.py --help
uv run --locked python -m unittest discover -s tests
```

The test suite uses generated data and model fixtures; it does not require benchmark datasets, credentials, a GPU, or pretrained weights. Installing dependencies requires network access unless they are already cached. The default PyTorch distribution can pull in CUDA libraries on Linux even if you only run on CPU.

Use only trusted model sources, checkpoints and run directories. Local PyTorch checkpoints and resume files use restricted loading (`weights_only=True`). Use tensor state dictionaries, not pickled model objects. Start a new run if an older `progress.pt` contains NumPy objects; there is no unrestricted fallback.

## Quick start: PatchTST on ETTh1

`configs/etth1/patchtst_tsa.json` specifies an ETTh1/PatchTST evaluation with a chronological train/validation/test split. With no checkpoint supplied, the configuration trains PatchTST before evaluation; limiting evaluation batches does not limit training. The CLI can fetch ETT datasets into the ignored `data/` directory. Outputs and trained checkpoints are written under `results/` by the included presets.

For a CPU smoke check on Linux, use one training epoch and one evaluation window (the training epoch still processes the training split):

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 uv run --locked python src/main.py \
  --config configs/etth1/patchtst_tsa.json --train_epochs 1 --batch_size 8 \
  --max_batches 1 --attack_max_iter 1 --attack_max_samples 1
```

The files in [`configs/etth1/`](configs/etth1/) and [`configs/etth2/`](configs/etth2/) are example configurations, not archived experiment runs. The CLI also accepts ETTh2, ETTm1 and ETTm2 through `--dataset`, or local data through `--data_path`.

### Compare which timestamps you change

After the quick start, reuse its checkpoint to compare TSA-selected, random, and last-three input timestamps. The first run creates a four-window manifest; the next two reuse it. Use a fresh output directory if you want to draw a new sample.

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1
for method in TSA SparseRandom SparseTail; do
  uv run --locked python src/main.py \
    --config configs/etth1/patchtst_tsa.json --mode attack \
    --checkpoint_path results/etth1_patchtst_tsa/seed_2026/best_checkpoint.pth \
    --attack_method "$method" --tau 3 --attack_max_iter 3 \
    --attack_max_samples 4 --batch_size 4 \
    --sample_manifest results/quickstart/support_windows.json \
    --experiment_name "support_${method}" --output_dir results/quickstart
done
```

Open `results/quickstart/support_<method>/seed_2026/metrics.json`. The clean MSE should match across runs; subtract it from `final/adv_mse` to see how the perturbation changed forecast error. A negative difference means the forecast was closer to the target on these windows. Check `selection_indices.jsonl` for the picked positions and `sample_metrics.jsonl` for individual errors, realized perturbation sizes, and `query_count`.

This CPU smoke check fixes the checkpoint, windows, number of selected timestamps, and nominal perturbation setting. It does **not** fix the realized perturbation norm or search cost: TSA searches, while the two baselines fix the positions. Four windows are enough to check the workflow, not to rank the methods.

## Evaluation options

The CLI exposes these input perturbations through `--attack_method`:

| Method | What it does |
| --- | --- |
| `TSA` | Temporally Sparse Attack: searches for a limited set of input timestamps to change |
| `SparseRandom`, `SparseTail` | Use random or final timestamps as fixed-position comparison baselines |
| `GWN` | Gaussian white-noise baseline |
| `FGSM`, `PGD` | Gradient-based perturbations for models that support input gradients |

## Forecasting models

| Model | How this repository uses it | Validation status (v0.1.0) |
| --- | --- | --- |
| PatchTST | Train or load a checkpoint | ETTh1 CPU smoke completed: one training epoch and one evaluation window |
| iTransformer, Timer | Train or load a checkpoint | Adapters and presets included; real-data reruns of this snapshot pending |
| MOMENT | Pretrained backbone with a trainable forecasting head | Adapter and presets included; real-weight rerun of this snapshot pending |
| TimesFM | Zero-shot forecasting with external weights | `uv sync --locked --extra timesfm` and package import verified; forecast rerun pending |
| LLMTime | Zero-shot adapter backed by a Hugging Face language model | Adapter included; real-weight rerun pending |

Expanded end-to-end validation is work in progress. Not every model–method combination is supported or tested.

## Inspect layers and read results

Use `--show_model_architecture` to list module names without running an evaluation. Supply `--c_in` explicitly for architecture-only inspection. Use `--target_layers` for a comma-separated manual selection or `--max_depth` to limit automatic selection.

```sh
uv run --locked python src/main.py --model_name PatchTST --c_in 7 --show_model_architecture
```

The ETTh1 smoke writes to `results/etth1_patchtst_tsa/seed_2026/`:

- `config.json` records the effective settings, and `metrics.json` reports clean and perturbed MSE and MAE.
- `layer_metrics.csv` reports activation divergence (including MSE, cosine distance and norm ratio) for the monitored modules.
- `sample_metrics.jsonl` records per-window metrics; the TSA selection files record the selected timestamps and their frequency and co-occurrence. Frequency and co-occurrence are descriptive, not causal.
- `best_checkpoint.pth` is produced when the run trains a model.

Start with [`src/main.py`](src/main.py) for the benchmark CLI, [`src/model.py`](src/model.py) for model adapters, and [`src/activation_patching.py`](src/activation_patching.py) for the separate intervention runner.

### How attack-evaluation metrics are aggregated

| Output | Calculation |
| --- | --- |
| `metrics.json`: `final/clean_mse`, `final/adv_mse` | After inverse scaling, compare each forecast with the same ground truth. Sum squared errors over all evaluated windows, forecast steps, and channels, then divide by the number of forecast values. MAE uses absolute errors instead. |
| `metrics.json`: `final/degradation` | `(adv_mse - clean_mse) / max(clean_mse, 1e-8)` using the two aggregate MSEs. This is a fraction: `0.05` means a 5% increase; a negative value means lower error after perturbation. It is not the average of per-window degradation ratios. |
| `sample_metrics.jsonl` | One record per evaluated window. `delta_mse` is perturbed minus clean MSE for that window. Input L∞ and L2 norms are calculated over all input timestamps and channels, in both standardized and original units. A timestamp counts as changed if any channel changes. |
| `selection_frequency.csv`, `selection_cooccurrence.csv` | For methods that record a selection mask, divide the number of windows selecting a position (or both positions in a pair) by the number of recorded masks. Positions are relative to the input window. Selection is based on the final mask, not all search iterations or the count of nonzero changes. |
| `layer_metrics.csv` | For each monitored layer, average the recorded activation-divergence values across all evaluated batches' activation instances, not the batch averages. These measure changes in activations, not forecast errors. |

Compare methods on the same checkpoint and windows, and check realized input norms and `query_count` (recorded for the sparse methods) before attributing differences to the method itself. These are descriptive aggregates, not confidence intervals.

This distribution excludes datasets, checkpoints, experiment logs, and manuscript materials.

## GPU compatibility

The local verification path above is CPU-only. Earlier benchmark revisions ran on a remote NVIDIA RTX 2080 Ti with Python 3.11.15 and PyTorch 2.5.1+cu124 (CUDA 12.4). This is historical compatibility evidence, not a guarantee for local CUDA or a GPU rerun of this distribution.

## License

Original TSA-Bench code is licensed under the [MIT License](LICENSE).

Third-party code retains its upstream licenses, including [Apache-2.0](licenses/PatchTST-Apache-2.0.txt) for PatchTST. See [Third-party notices](THIRD_PARTY_NOTICES.md) for the files covered, local changes and license texts.

