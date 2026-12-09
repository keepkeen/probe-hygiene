"""Uncertainty reports for paper-facing Probe Hygiene result tables."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def split_row_label(label: str) -> Tuple[str, str]:
    parts = [part.strip() for part in label.split("|")]
    if len(parts) >= 2:
        return parts[0], parts[1]
    return label, ""


def find_metric_row(
    rows: Sequence[Mapping[str, Any]],
    split: str,
    layer: int,
    task: str = "target_label",
) -> Optional[Mapping[str, Any]]:
    for row in rows:
        if str(row.get("split", "")) != split:
            continue
        if int(row.get("layer", -100_000)) != layer:
            continue
        if str(row.get("task", "target_label")) != task:
            continue
        return row
    return None


def accuracy_and_count(row: Mapping[str, Any]) -> Tuple[float, int, int]:
    accuracy = float(row.get("accuracy", row.get("balanced_accuracy", 0.0)))
    n = int(row.get("test_n", 0))
    if n <= 0:
        raise ValueError(f"Metric row is missing positive test_n: {row}")
    correct = int(round(accuracy * n))
    correct = max(0, min(n, correct))
    return accuracy, n, correct


def wilson_interval(correct: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        raise ValueError("Wilson interval requires n > 0")
    phat = correct / float(n)
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / denom
    half = (
        z
        * math.sqrt((phat * (1.0 - phat) + z * z / (4.0 * n)) / n)
        / denom
    )
    return max(0.0, center - half), min(1.0, center + half)


def aggregate_binomial_drop_interval(
    random_correct: int,
    random_n: int,
    counterfactual_correct: int,
    counterfactual_n: int,
    *,
    samples: int,
    seed: int,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    p_random = random_correct / float(random_n)
    p_counterfactual = counterfactual_correct / float(counterfactual_n)
    random_draws = rng.binomial(random_n, p_random, size=samples) / float(random_n)
    counterfactual_draws = (
        rng.binomial(counterfactual_n, p_counterfactual, size=samples)
        / float(counterfactual_n)
    )
    deltas = random_draws - counterfactual_draws
    low, high = np.quantile(deltas, [0.025, 0.975])
    return float(low), float(high)


def normal_two_proportion_p_value(
    correct_a: int,
    n_a: int,
    correct_b: int,
    n_b: int,
) -> Optional[float]:
    if n_a <= 0 or n_b <= 0:
        return None
    p_a = correct_a / float(n_a)
    p_b = correct_b / float(n_b)
    pooled = (correct_a + correct_b) / float(n_a + n_b)
    variance = pooled * (1.0 - pooled) * (1.0 / n_a + 1.0 / n_b)
    if variance <= 0.0:
        return 1.0 if abs(p_a - p_b) < 1e-12 else 0.0
    z = abs(p_a - p_b) / math.sqrt(variance)
    return float(math.erfc(z / math.sqrt(2.0)))


def fmt_number(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if value < 0.001 and value > 0.0:
        return "<0.001"
    return f"{value:.{digits}f}"


def fmt_ci(interval: Tuple[float, float]) -> str:
    return f"[{interval[0]:.3f}, {interval[1]:.3f}]"


def build_uncertainty_rows(
    report_card: Mapping[str, Any],
    *,
    base_dir: Path,
    bootstrap_samples: int = 20_000,
    seed: int = 17,
) -> List[Dict[str, Any]]:
    inputs_by_label = {str(item["label"]): Path(str(item["path"])) for item in report_card["inputs"]}
    rows: List[Dict[str, Any]] = []
    for index, card_row in enumerate(report_card["rows"]):
        label = str(card_row["label"])
        benchmark, model = split_row_label(label)
        result_path = inputs_by_label[label]
        full_path = result_path if result_path.is_absolute() else base_dir / result_path
        result = read_json(full_path)
        layer = int(card_row["layer"])
        random_row = find_metric_row(result.get("linear_probes", []), "random", layer)
        counterfactual_row = find_metric_row(
            result.get("linear_probes", []), "counterfactual", layer
        )
        if random_row is None or counterfactual_row is None:
            raise ValueError(f"Missing random/counterfactual target rows for {label} layer {layer}")
        random_acc, random_n, random_correct = accuracy_and_count(random_row)
        cf_acc, cf_n, cf_correct = accuracy_and_count(counterfactual_row)
        random_ci = wilson_interval(random_correct, random_n)
        cf_ci = wilson_interval(cf_correct, cf_n)
        drop = random_acc - cf_acc
        drop_ci = aggregate_binomial_drop_interval(
            random_correct,
            random_n,
            cf_correct,
            cf_n,
            samples=bootstrap_samples,
            seed=seed + index,
        )
        shuffle_row = find_metric_row(
            result.get("label_shuffle_controls", []), "counterfactual", layer
        )
        shuffle_payload = None
        if shuffle_row is not None:
            shuffle_acc, shuffle_n, shuffle_correct = accuracy_and_count(shuffle_row)
            shuffle_payload = {
                "accuracy": shuffle_acc,
                "test_n": shuffle_n,
                "correct": shuffle_correct,
                "wilson_95": wilson_interval(shuffle_correct, shuffle_n),
                "counterfactual_minus_shuffle": cf_acc - shuffle_acc,
                "independent_two_proportion_p": normal_two_proportion_p_value(
                    cf_correct, cf_n, shuffle_correct, shuffle_n
                ),
            }
        rows.append(
            {
                "label": label,
                "benchmark": benchmark,
                "model": model,
                "layer": layer,
                "result_path": str(result_path),
                "random": {
                    "accuracy": random_acc,
                    "test_n": random_n,
                    "correct": random_correct,
                    "wilson_95": random_ci,
                },
                "counterfactual": {
                    "accuracy": cf_acc,
                    "test_n": cf_n,
                    "correct": cf_correct,
                    "wilson_95": cf_ci,
                },
                "random_to_counterfactual_drop": drop,
                "aggregate_binomial_drop_95": drop_ci,
                "shuffle_counterfactual": shuffle_payload,
            }
        )
    return rows


def write_markdown_report(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path,
    *,
    bootstrap_samples: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Main Result Uncertainty Audit",
        "",
        "This report is generated from the paper-facing report card and existing probe-result JSON files.",
        "",
        "Method:",
        "",
        "- Wilson 95% intervals are computed from the recorded accuracy and `test_n`.",
        "- Random-to-counterfactual drop intervals use a deterministic aggregate binomial bootstrap over the recorded counts.",
        "- Counterfactual-vs-shuffle p-values use an independent two-proportion normal approximation.",
        "- These are stronger than point estimates, but they are not paired prediction-level bootstrap tests because the current result JSON files do not store per-example predictions.",
        f"- Aggregate bootstrap samples: {bootstrap_samples}.",
        "",
        "## Main Rows",
        "",
        "| benchmark | model | layer | random acc (95% CI) | counterfactual acc (95% CI) | drop (agg. 95% CI) | shuffle CF | CF - shuffle p |",
        "| --- | --- | ---: | --- | --- | --- | --- | ---: |",
    ]
    for row in rows:
        random_payload = row["random"]
        cf_payload = row["counterfactual"]
        shuffle_payload = row.get("shuffle_counterfactual")
        if shuffle_payload is None:
            shuffle_text = "n/a"
            p_text = "n/a"
        else:
            shuffle_text = (
                f"{shuffle_payload['accuracy']:.3f} "
                f"{fmt_ci(tuple(shuffle_payload['wilson_95']))}"
            )
            p_text = fmt_number(shuffle_payload.get("independent_two_proportion_p"))
        lines.append(
            "| {benchmark} | {model} | {layer} | {random:.3f} {random_ci} | "
            "{cf:.3f} {cf_ci} | {drop:.3f} {drop_ci} | {shuffle} | {p} |".format(
                benchmark=row["benchmark"],
                model=row["model"],
                layer=row["layer"],
                random=random_payload["accuracy"],
                random_ci=fmt_ci(tuple(random_payload["wilson_95"])),
                cf=cf_payload["accuracy"],
                cf_ci=fmt_ci(tuple(cf_payload["wilson_95"])),
                drop=row["random_to_counterfactual_drop"],
                drop_ci=fmt_ci(tuple(row["aggregate_binomial_drop_95"])),
                shuffle=shuffle_text,
                p=p_text,
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Controlled reasoning and TruthfulQA rows have large positive drop intervals whose lower bounds remain far from zero.",
            "- FEVER remains the boundary condition: Qwen2.5-3B is above its shuffle control, while Qwen2.5-1.5B, Qwen2.5-7B, and Llama-3.1-8B layer 28 are close to or below their shuffle controls.",
            "- The correct next upgrade, if needed, is to regenerate probe outputs with per-example predictions and run paired bootstrap or McNemar-style tests.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def build_uncertainty_report(
    report_card_path: Path,
    output_json: Path,
    report_markdown: Path,
    *,
    base_dir: Path,
    bootstrap_samples: int = 20_000,
    seed: int = 17,
) -> Dict[str, Any]:
    report_card = read_json(report_card_path)
    rows = build_uncertainty_rows(
        report_card,
        base_dir=base_dir,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    result = {
        "report_card": str(report_card_path),
        "method": {
            "accuracy_interval": "Wilson 95%",
            "drop_interval": "aggregate binomial bootstrap over recorded counts",
            "counterfactual_vs_shuffle": "independent two-proportion normal approximation",
            "paired_prediction_bootstrap": False,
            "bootstrap_samples": int(bootstrap_samples),
            "seed": int(seed),
        },
        "rows": rows,
    }
    write_json(result, output_json)
    write_markdown_report(rows, report_markdown, bootstrap_samples=bootstrap_samples)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build uncertainty report for Probe Hygiene paper result rows."
    )
    parser.add_argument(
        "--report-card",
        type=Path,
        default=Path("artifacts/results/probe_reliability_report_card.json"),
        help="Probe reliability report-card JSON.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("artifacts/results/main_results_uncertainty.json"),
        help="Output JSON path.",
    )
    parser.add_argument(
        "--report-markdown",
        type=Path,
        default=Path("reports/main_results_uncertainty.md"),
        help="Output Markdown report path.",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("."),
        help="Base directory used to resolve relative artifact paths.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=20_000,
        help="Number of aggregate binomial bootstrap samples for drop intervals.",
    )
    parser.add_argument("--seed", type=int, default=17)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    build_uncertainty_report(
        report_card_path=args.report_card,
        output_json=args.output_json,
        report_markdown=args.report_markdown,
        base_dir=args.base_dir,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
