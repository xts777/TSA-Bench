"""Compare completed TSA experiment artifact directories."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


PROTOCOL_FIELDS = (
    "dataset", "train_ratio", "val_ratio", "seq_len", "pred_len", "attack_method",
    "tau", "epsilon", "tsa_perturbation_mode", "attack_max_iter", "seed",
    "target_layers", "max_depth",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_run(path: Path) -> dict[str, Any]:
    required = ("config.json", "metrics.json", "layer_metrics.csv", "selection_frequency.csv")
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise ValueError(f"{path}: missing required artifacts: {', '.join(missing)}")

    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    layers = _read_csv(path / "layer_metrics.csv")
    frequency_rows = _read_csv(path / "selection_frequency.csv")
    frequencies = np.array([float(row["frequency"]) for row in frequency_rows])
    samples = _read_jsonl(path / "sample_metrics.jsonl")
    cooccurrence_path = path / "selection_cooccurrence.csv"
    cooccurrences = _read_csv(cooccurrence_path) if cooccurrence_path.exists() else []
    return {
        "path": str(path),
        "name": config.get("model_name", path.parent.name),
        "config": config,
        "metrics": metrics,
        "layers": layers,
        "frequencies": frequencies,
        "samples": samples,
        "cooccurrences": cooccurrences,
    }


def validate_runs(runs: list[dict[str, Any]]) -> None:
    reference = runs[0]

    def protocol_value(config, field):
        value = config.get(field)
        return "relative" if field == "tsa_perturbation_mode" and value is None else value

    for run in runs[1:]:
        mismatches = [
            field for field in PROTOCOL_FIELDS
            if protocol_value(run["config"], field) != protocol_value(reference["config"], field)
        ]
        if mismatches:
            details = ", ".join(
                f"{field}={protocol_value(reference['config'], field)!r}/"
                f"{protocol_value(run['config'], field)!r}"
                for field in mismatches
            )
            raise ValueError(f"Incompatible protocols for {reference['name']} and {run['name']}: {details}")
        if len(run["frequencies"]) != len(reference["frequencies"]):
            raise ValueError("Selection-frequency vectors have different lengths.")

    sample_sets = [set(record["dataset_index"] for record in run["samples"]) for run in runs]
    populated = [indices for indices in sample_sets if indices]
    if len(populated) > 1 and any(indices != populated[0] for indices in populated[1:]):
        raise ValueError("Runs do not contain the same dataset indices in sample_metrics.jsonl.")


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2
        start = end
    return ranks


def _correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _top_indices(values: np.ndarray, top_k: int) -> list[int]:
    return np.argsort(-values, kind="stable")[:top_k].astype(int).tolist()


def _top_pairs(rows: list[dict[str, str]], top_k: int) -> list[list[int]]:
    pairs = [
        (float(row["frequency"]), int(row["time_index_a"]), int(row["time_index_b"]))
        for row in rows
        if int(row["time_index_a"]) < int(row["time_index_b"]) and float(row["frequency"]) > 0
    ]
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    return [[left, right] for _, left, right in pairs[:top_k]]


def _layer_summary(rows: list[dict[str, str]]) -> dict[str, Any]:
    if not rows:
        return {}
    values = np.array([float(row["mse"]) for row in rows])
    max_index = int(np.argmax(values))
    jumps = np.diff(values)
    jump_index = int(np.argmax(jumps)) + 1 if len(jumps) else None
    return {
        "max_mse_layer": rows[max_index]["layer"],
        "max_mse": float(values[max_index]),
        "largest_mse_jump": None if jump_index is None else {
            "from": rows[jump_index - 1]["layer"],
            "to": rows[jump_index]["layer"],
            "increase": float(jumps[jump_index - 1]),
        },
    }


def compare_runs(runs: list[dict[str, Any]], top_k: int = 5) -> dict[str, Any]:
    validate_runs(runs)
    summaries = []
    for run in runs:
        samples = run["samples"]
        summaries.append({
            "model": run["name"],
            "path": run["path"],
            **run["metrics"],
            "top_selected_indices": _top_indices(run["frequencies"], top_k),
            "top_cooccurrences": _top_pairs(run["cooccurrences"], top_k),
            "mean_query_count": (
                float(np.mean([record["query_count"] for record in samples]))
                if samples and all("query_count" in record for record in samples) else None
            ),
            "mean_selection_iterations": (
                float(np.mean([len(record.get("selection_history", [])) for record in samples]))
                if samples else None
            ),
            **_layer_summary(run["layers"]),
        })

    pairwise = []
    for left_index, left in enumerate(runs):
        for right in runs[left_index + 1:]:
            left_top = set(_top_indices(left["frequencies"], top_k))
            right_top = set(_top_indices(right["frequencies"], top_k))
            left_pairs = {tuple(pair) for pair in _top_pairs(left["cooccurrences"], top_k)}
            right_pairs = {tuple(pair) for pair in _top_pairs(right["cooccurrences"], top_k)}
            sample_correlation = None
            if left["samples"] and right["samples"]:
                left_samples = {record["dataset_index"]: record for record in left["samples"]}
                right_samples = {record["dataset_index"]: record for record in right["samples"]}
                indices = [
                    index for index in sorted(left_samples.keys() & right_samples.keys())
                    if "degradation" in left_samples[index] and "degradation" in right_samples[index]
                ]
                sample_correlation = _correlation(
                    np.array([left_samples[index]["degradation"] for index in indices]),
                    np.array([right_samples[index]["degradation"] for index in indices]),
                )
            pairwise.append({
                "models": [left["name"], right["name"]],
                "selection_spearman": _correlation(
                    _rank(left["frequencies"]), _rank(right["frequencies"])
                ),
                "top_k_jaccard": len(left_top & right_top) / len(left_top | right_top),
                "shared_top_indices": sorted(left_top & right_top),
                "cooccurrence_top_k_jaccard": (
                    len(left_pairs & right_pairs) / len(left_pairs | right_pairs)
                    if left_pairs | right_pairs else None
                ),
                "sample_degradation_correlation": sample_correlation,
            })
    return {"protocol": {field: runs[0]["config"].get(field) for field in PROTOCOL_FIELDS},
            "runs": summaries, "pairwise": pairwise}


def compare_paired_defense(
    standard: dict[str, Any], defense: dict[str, Any], bootstrap_samples: int = 5000
) -> dict[str, Any]:
    validate_runs([standard, defense])
    standard_samples = {row["dataset_index"]: row for row in standard["samples"]}
    defense_samples = {row["dataset_index"]: row for row in defense["samples"]}
    if not standard_samples or standard_samples.keys() != defense_samples.keys():
        raise ValueError("Paired defense analysis requires matching sample metrics.")

    rows = []
    for index in sorted(standard_samples):
        baseline = standard_samples[index]
        defended = defense_samples[index]
        baseline_increment = baseline["adv_mse"] - baseline["clean_mse"]
        defense_increment = defended["adv_mse"] - defended["clean_mse"]
        baseline_selected = set(baseline.get("selection_history", [[]])[-1])
        defense_selected = set(defended.get("selection_history", [[]])[-1])
        union = baseline_selected | defense_selected
        rows.append({
            "dataset_index": index,
            "standard_clean_mse": baseline["clean_mse"],
            "standard_adv_mse": baseline["adv_mse"],
            "defense_clean_mse": defended["clean_mse"],
            "defense_adv_mse": defended["adv_mse"],
            "clean_cost": defended["clean_mse"] - baseline["clean_mse"],
            "standard_attack_increment": baseline_increment,
            "defense_attack_increment": defense_increment,
            "defense_effect": baseline_increment - defense_increment,
            "selection_jaccard": len(baseline_selected & defense_selected) / len(union) if union else 1.0,
        })

    effects = np.array([row["defense_effect"] for row in rows])
    clean_costs = np.array([row["clean_cost"] for row in rows])
    baseline_clean = np.array([row["standard_clean_mse"] for row in rows])
    trim = int(len(effects) * 0.1)
    trimmed = np.sort(effects)[trim:len(effects) - trim] if trim else effects
    rng = np.random.default_rng(2026)
    bootstrap_means = np.array([
        np.mean(rng.choice(effects, size=len(effects), replace=True))
        for _ in range(bootstrap_samples)
    ])
    return {
        "sample_count": len(rows),
        "improved_count": int(np.sum(effects > 0)),
        "mean_defense_effect": float(np.mean(effects)),
        "median_defense_effect": float(np.median(effects)),
        "trimmed_mean_defense_effect": float(np.mean(trimmed)),
        "mean_effect_bootstrap_95_ci": np.quantile(bootstrap_means, [0.025, 0.975]).tolist(),
        "mean_clean_cost": float(np.mean(clean_costs)),
        "clean_cost_effect_correlation": _correlation(clean_costs, effects),
        "baseline_clean_effect_correlation": _correlation(baseline_clean, effects),
        "mean_selection_jaccard": float(np.mean([row["selection_jaccard"] for row in rows])),
        "rows": rows,
    }


def write_paired_defense_report(report: dict[str, Any], output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {key: value for key, value in report.items() if key != "rows"}
    (output_dir / "paired_analysis.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (output_dir / "paired_sample_analysis.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=report["rows"][0])
        writer.writeheader()
        writer.writerows(report["rows"])

    plots = (
        ("clean_cost", "defense_effect", "clean_cost_vs_defense_effect.png"),
        ("standard_clean_mse", "defense_effect", "baseline_clean_vs_defense_effect.png"),
    )
    for x_field, y_field, filename in plots:
        plt.figure()
        plt.scatter([row[x_field] for row in report["rows"]],
                    [row[y_field] for row in report["rows"]])
        plt.axhline(0, color="black", linewidth=0.8)
        plt.xlabel(x_field)
        plt.ylabel(y_field)
        plt.tight_layout()
        plt.savefig(output_dir / filename)
        plt.close()
    plt.figure()
    plt.hist([row["defense_effect"] for row in report["rows"]])
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("defense_effect")
    plt.ylabel("samples")
    plt.tight_layout()
    plt.savefig(output_dir / "defense_effect_histogram.png")
    plt.close()


def write_report(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "comparison.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    fields = ["model", "final/clean_mse", "final/adv_mse", "final/degradation",
              "evaluated_samples", "mean_query_count", "max_mse_layer", "max_mse"]
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["runs"])

    lines = ["# TSA experiment comparison", "", "## Runs", "",
             "| Model | Clean MSE | Attack MSE | Degradation | Top indices | Max MSE layer |",
             "| --- | ---: | ---: | ---: | --- | --- |"]
    for run in report["runs"]:
        lines.append(
            f"| {run['model']} | {run.get('final/clean_mse', 'N/A')} | "
            f"{run.get('final/adv_mse', 'N/A')} | {run.get('final/degradation', 'N/A')} | "
            f"{run['top_selected_indices']} | {run.get('max_mse_layer', 'N/A')} |"
        )
    lines += ["", "## Pairwise selection comparison", "",
              "| Models | Spearman | Top-k Jaccard | Shared indices | Sample degradation correlation |",
              "| --- | ---: | ---: | --- | ---: |"]
    for pair in report["pairwise"]:
        lines.append(
            f"| {' / '.join(pair['models'])} | {pair['selection_spearman']} | "
            f"{pair['top_k_jaccard']} | {pair['shared_top_indices']} | "
            f"{pair['sample_degradation_correlation']} |"
        )
    (output_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Run directories containing artifacts.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--paired-defense", action="store_true",
        help="Treat the first run as standard and the second as its defended counterpart.",
    )
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k must be positive")
    report = compare_runs([load_run(path) for path in args.runs], args.top_k)
    write_report(report, args.output)
    if args.paired_defense:
        if len(args.runs) != 2:
            parser.error("--paired-defense requires exactly two runs")
        write_paired_defense_report(
            compare_paired_defense(*(load_run(path) for path in args.runs)), args.output
        )
    print(f"Comparison written to {args.output}")


if __name__ == "__main__":
    main()
