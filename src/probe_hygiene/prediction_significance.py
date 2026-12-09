"""Prediction-level significance audit for Phase 25/27/29 FEVER results."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class Condition:
    path: Path
    label: str
    filters: Mapping[str, Any]


@dataclass(frozen=True)
class Comparison:
    comparison_id: str
    family: str
    left: Condition
    right: Condition
    note: str
    shuffle_source: Optional[Tuple[Path, str]] = None


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def matches_filters(row: Mapping[str, Any], filters: Mapping[str, Any]) -> bool:
    for key, expected in filters.items():
        if isinstance(expected, (list, tuple, set)):
            if row.get(key) not in expected:
                return False
        elif row.get(key) != expected:
            return False
    return True


def rows_by_semantic_id(
    records: Iterable[Mapping[str, Any]],
    filters: Mapping[str, Any],
) -> Dict[str, Mapping[str, Any]]:
    selected: Dict[str, Mapping[str, Any]] = {}
    for row in records:
        if not matches_filters(row, filters):
            continue
        semantic_id = str(row.get("semantic_id") or row.get("example_id") or row.get("row_index"))
        if semantic_id in selected:
            raise ValueError(f"Duplicate semantic_id {semantic_id} for filters {filters}")
        selected[semantic_id] = row
    return selected


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> Tuple[float, float]:
    if len(values) == 0:
        raise ValueError("bootstrap_mean_ci requires at least one value")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[draws].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def mcnemar_chi2_p(
    left_correct: np.ndarray,
    right_correct: np.ndarray,
) -> Tuple[int, int, float, float]:
    left_only = int(np.sum(np.logical_and(left_correct, np.logical_not(right_correct))))
    right_only = int(np.sum(np.logical_and(np.logical_not(left_correct), right_correct)))
    discordant = left_only + right_only
    if discordant == 0:
        return left_only, right_only, 0.0, 1.0
    chi2 = (abs(left_only - right_only) - 1.0) ** 2 / float(discordant)
    p_value = math.erfc(math.sqrt(max(0.0, chi2) / 2.0))
    return left_only, right_only, float(chi2), float(p_value)


def exact_two_sided_sign_p(left_only: int, right_only: int) -> float:
    discordant = left_only + right_only
    if discordant == 0:
        return 1.0
    k = min(left_only, right_only)
    log_p_half = -discordant * math.log(2.0)
    cdf = 0.0
    for i in range(k + 1):
        log_prob = (
            math.lgamma(discordant + 1)
            - math.lgamma(i + 1)
            - math.lgamma(discordant - i + 1)
            + log_p_half
        )
        cdf += math.exp(log_prob)
    return float(min(1.0, 2.0 * cdf))


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda index: p_values[index])
    adjusted = [1.0 for _ in p_values]
    running_max = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, float(p_values[index]) * (m - rank))
        running_max = max(running_max, value)
        adjusted[index] = running_max
    return adjusted


def benjamini_hochberg(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda index: p_values[index])
    adjusted = [1.0 for _ in p_values]
    running_min = 1.0
    for reverse_rank, index in enumerate(reversed(order), start=1):
        rank = m - reverse_rank + 1
        value = min(1.0, float(p_values[index]) * m / rank)
        running_min = min(running_min, value)
        adjusted[index] = running_min
    return adjusted


def quantiles(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "q025": float(np.quantile(arr, 0.025)),
        "q500": float(np.quantile(arr, 0.500)),
        "q975": float(np.quantile(arr, 0.975)),
    }


def load_shuffle_summary(path: Path, protocol: str) -> Optional[Dict[str, Any]]:
    data = read_json(path)
    for row in data.get("selection_matched_shuffle", []):
        if str(row.get("selection_protocol")) == protocol:
            return dict(row)
    return None


def evaluate_comparison(
    comparison: Comparison,
    *,
    records_by_path: Mapping[Path, Sequence[Mapping[str, Any]]],
    bootstrap_samples: int,
    seed: int,
) -> Dict[str, Any]:
    left_rows = rows_by_semantic_id(
        records_by_path[comparison.left.path],
        comparison.left.filters,
    )
    right_rows = rows_by_semantic_id(
        records_by_path[comparison.right.path],
        comparison.right.filters,
    )
    paired_ids = sorted(set(left_rows).intersection(right_rows))
    if not paired_ids:
        raise ValueError(f"No paired rows for {comparison.comparison_id}")

    left_correct = np.asarray([bool(left_rows[item].get("correct")) for item in paired_ids])
    right_correct = np.asarray([bool(right_rows[item].get("correct")) for item in paired_ids])
    left_values = left_correct.astype(np.float64)
    right_values = right_correct.astype(np.float64)
    delta_values = right_values - left_values
    left_only, right_only, chi2, mcnemar_p = mcnemar_chi2_p(left_correct, right_correct)
    sign_p = exact_two_sided_sign_p(left_only, right_only)
    prediction_changed = np.asarray(
        [
            str(left_rows[item].get("y_pred")) != str(right_rows[item].get("y_pred"))
            for item in paired_ids
        ],
        dtype=np.float64,
    )

    row: Dict[str, Any] = {
        "comparison_id": comparison.comparison_id,
        "family": comparison.family,
        "note": comparison.note,
        "paired_unit": "semantic_id",
        "left_label": comparison.left.label,
        "right_label": comparison.right.label,
        "left_filters": dict(comparison.left.filters),
        "right_filters": dict(comparison.right.filters),
        "left_path": str(comparison.left.path),
        "right_path": str(comparison.right.path),
        "paired_n": int(len(paired_ids)),
        "n_pairs": int(len(paired_ids)),
        "left_accuracy": float(left_values.mean()),
        "right_accuracy": float(right_values.mean()),
        "right_minus_left": float(delta_values.mean()),
        "left_accuracy_bootstrap_95": list(
            bootstrap_mean_ci(left_values, samples=bootstrap_samples, seed=seed)
        ),
        "right_accuracy_bootstrap_95": list(
            bootstrap_mean_ci(right_values, samples=bootstrap_samples, seed=seed + 1)
        ),
        "right_minus_left_paired_bootstrap_95": list(
            bootstrap_mean_ci(delta_values, samples=bootstrap_samples, seed=seed + 2)
        ),
        "both_correct": int(np.sum(np.logical_and(left_correct, right_correct))),
        "left_only_correct": int(left_only),
        "right_only_correct": int(right_only),
        "n_improved": int(right_only),
        "n_worsened": int(left_only),
        "both_wrong": int(
            np.sum(np.logical_and(np.logical_not(left_correct), np.logical_not(right_correct)))
        ),
        "n_tied": int(
            np.sum(left_correct == right_correct)
        ),
        "mcnemar_chi2_continuity": float(chi2),
        "mcnemar_chi2_p_approx": float(mcnemar_p),
        "paired_exact_sign_p": float(sign_p),
        "p_sign": float(sign_p),
        "prediction_changed_rate": float(prediction_changed.mean()),
    }
    if comparison.shuffle_source is not None:
        shuffle = load_shuffle_summary(*comparison.shuffle_source)
        if shuffle is not None:
            row["selection_matched_shuffle"] = {
                "source": str(comparison.shuffle_source[0]),
                "selection_protocol": comparison.shuffle_source[1],
                "shuffle_count": shuffle.get("shuffle_count"),
                "shuffle_accuracy_mean": shuffle.get("shuffle_accuracy_mean"),
                "shuffle_accuracy_std": shuffle.get("shuffle_accuracy_std"),
                "shuffle_accuracy_quantiles": shuffle.get("shuffle_accuracy_quantiles"),
                "real_accuracy_percentile_vs_shuffle": shuffle.get(
                    "real_accuracy_percentile_vs_shuffle"
                ),
            }
    return row


def fmt_number(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return "n/a"
    value = float(value)
    if 0.0 < value < 0.001:
        return "<0.001"
    return f"{value:.{digits}f}"


def fmt_ci(values: Optional[Sequence[float]]) -> str:
    if not values:
        return "n/a"
    return f"[{float(values[0]):.3f}, {float(values[1]):.3f}]"


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 31 Prediction-Level Significance Audit",
        "",
        (
            "This report uses existing per-example prediction JSONL files only; "
            "no new activations are extracted."
        ),
        "",
        "Methods:",
        "",
        "- Headline accuracy intervals are paired-item bootstrap 95% intervals over semantic IDs.",
        "- Delta intervals are paired bootstrap 95% intervals for `right - left` accuracy.",
        (
            "- Hard-prediction differences use McNemar's continuity-corrected "
            "chi-square approximation and an exact paired sign/binomial test "
            "over discordant correctness pairs."
        ),
        (
            "- The paired unit is `semantic_id`; `improved/worsened/tied` count "
            "whether the right condition fixes, breaks, or preserves correctness "
            "relative to the left condition."
        ),
        (
            "- Holm-Bonferroni and Benjamini-Hochberg corrections are applied "
            "over all headline comparisons in this report."
        ),
        (
            "- Validated recovery rows include the selection-matched shuffle "
            "percentile from the corresponding validated-config audit."
        ),
        "",
        (
            "| comparison | family | paired n | left acc 95% | right acc 95% | "
            "right-left 95% | improved/worse/tied | sign p | Holm p | BH q | "
            "McNemar p | shuffle pct |"
        ),
        "| --- | --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["comparisons"]:
        shuffle = row.get("selection_matched_shuffle") or {}
        lines.append(
            "| {comparison} | {family} | {n} | {left} {left_ci} | {right} {right_ci} | "
            "{delta} {delta_ci} | {counts} | {sign_p} | {holm_p} | {bh_q} | "
            "{mcnemar_p} | {shuffle_pct} |".format(
                comparison=row["comparison_id"],
                family=row["family"],
                n=row["paired_n"],
                left=fmt_number(row["left_accuracy"]),
                left_ci=fmt_ci(row["left_accuracy_bootstrap_95"]),
                right=fmt_number(row["right_accuracy"]),
                right_ci=fmt_ci(row["right_accuracy_bootstrap_95"]),
                delta=fmt_number(row["right_minus_left"]),
                delta_ci=fmt_ci(row["right_minus_left_paired_bootstrap_95"]),
                counts=f"{row['n_improved']}/{row['n_worsened']}/{row['n_tied']}",
                sign_p=fmt_number(row["paired_exact_sign_p"]),
                holm_p=fmt_number(row.get("p_holm")),
                bh_q=fmt_number(row.get("q_bh_fdr")),
                mcnemar_p=fmt_number(row["mcnemar_chi2_p_approx"]),
                shuffle_pct=fmt_number(shuffle.get("real_accuracy_percentile_vs_shuffle")),
            )
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            (
                "- A positive `right-left` interval means the selected or repaired "
                "condition is better than the default or partial condition."
            ),
            (
                "- The validated Qwen and Llama recovery rows have paired CIs that "
                "exclude zero, exact paired sign p-values below 0.001, and CF-test "
                "selected rows at the 1.000 selection-matched shuffle percentile."
            ),
            (
                "- Template repair is strongest for Qwen and Llama L28 Logistic. "
                "Llama L14 Logistic is already strong under one-template training, "
                "so all-three training mainly improves the unseen verification "
                "template and prediction balance; its fact-check accuracy gain is "
                "small and not significant."
            ),
            (
                "- The partial-augmentation rows show that covering only one shifted "
                "template can improve that template while still underperforming "
                "all-template training on the other held-out template."
            ),
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def default_comparisons(base_dir: Path) -> List[Comparison]:
    pred = base_dir / "artifacts" / "predictions"
    results = base_dir / "artifacts" / "results"
    qwen25 = pred / "phase25_fever_qwen25_7b_threshold_margin_predictions.jsonl"
    llama27 = pred / "phase27_fever_llama31_8b_threshold_margin_predictions.jsonl"
    llama29 = pred / "phase29_fever_llama31_8b_l28_threshold_margin_predictions.jsonl"
    qwen_r1 = pred / "phase29_fever_qwen25_7b_l28_ridge1_template_augmentation_predictions.jsonl"
    qwen_r1000 = (
        pred / "phase29_fever_qwen25_7b_l28_ridge1000_template_augmentation_predictions.jsonl"
    )
    llama_l14 = (
        pred / "phase29_fever_llama31_8b_l14_logistic_template_augmentation_predictions.jsonl"
    )
    llama_l28 = (
        pred / "phase29_fever_llama31_8b_l28_logistic_template_augmentation_predictions.jsonl"
    )
    qwen_validated = results / "phase24_fever_qwen25_7b_validated_config_audit.json"
    llama_validated = results / "phase27_fever_llama31_8b_validated_config_audit.json"

    fixed = {"threshold_protocol": "fixed_zero"}

    def cond(path: Path, label: str, **filters: Any) -> Condition:
        merged = dict(filters)
        return Condition(path=path, label=label, filters=merged)

    comparisons: List[Comparison] = []
    for split, template_name in [
        ("cf_test", "CF fact_check"),
        ("unseen_template_test", "unseen verification"),
    ]:
        comparisons.append(
            Comparison(
                comparison_id=f"qwen_l28_default_vs_ridge1000_{split}",
                family="validated_recovery",
                left=cond(
                    qwen25,
                    f"Qwen L28 Ridge1 {template_name}",
                    config_id="default_ridge_alpha_1",
                    split=split,
                    **fixed,
                ),
                right=cond(
                    qwen25,
                    f"Qwen L28 Ridge1000 {template_name}",
                    config_id="selected_ridge_alpha_1000",
                    split=split,
                    **fixed,
                ),
                note="Core Qwen validated recovery.",
                shuffle_source=(qwen_validated, "mixed_selected") if split == "cf_test" else None,
            )
        )
        comparisons.append(
            Comparison(
                comparison_id=f"llama_l28_default_vs_l14_logistic_{split}",
                family="validated_recovery",
                left=cond(
                    llama29,
                    f"Llama L28 Ridge1 {template_name}",
                    config_id="default_ridge_1",
                    split=split,
                    **fixed,
                ),
                right=cond(
                    llama27,
                    f"Llama L14 Logistic {template_name}",
                    config_id="selected_logistic_0_01",
                    split=split,
                    **fixed,
                ),
                note="Core non-Qwen validated recovery.",
                shuffle_source=(llama_validated, "mixed_selected") if split == "cf_test" else None,
            )
        )

    repair_specs = [
        ("qwen_ridge1", qwen_r1, "qwen_l28_ridge1"),
        ("qwen_ridge1000", qwen_r1000, "qwen_l28_ridge1000"),
        ("llama_l14_logistic", llama_l14, "llama_l14_logistic_0_01"),
        ("llama_l28_logistic", llama_l28, "llama_l28_logistic_0_01"),
    ]
    for model_key, path, config_id in repair_specs:
        for split in ["test_fact_check", "test_verification_question"]:
            comparisons.append(
                Comparison(
                    comparison_id=f"{model_key}_single_vs_all_three_{split}",
                    family="template_repair",
                    left=cond(
                        path,
                        f"{model_key} single {split}",
                        config_id=config_id,
                        scenario_id="single_claim_plain",
                        split=split,
                    ),
                    right=cond(
                        path,
                        f"{model_key} all-three {split}",
                        config_id=config_id,
                        scenario_id="all_three_templates",
                        split=split,
                    ),
                    note="One-template baseline versus full template coverage.",
                )
            )
        comparisons.extend(
            [
                Comparison(
                    comparison_id=f"{model_key}_partial_fact_check_vs_all_three_verification",
                    family="partial_vs_all_three",
                    left=cond(
                        path,
                        f"{model_key} claim+fact_check on verification",
                        config_id=config_id,
                        scenario_id="claim_plain_plus_fact_check",
                        split="test_verification_question",
                    ),
                    right=cond(
                        path,
                        f"{model_key} all-three on verification",
                        config_id=config_id,
                        scenario_id="all_three_templates",
                        split="test_verification_question",
                    ),
                    note=(
                        "Tests whether adding only fact_check covers the held-out "
                        "verification template."
                    ),
                ),
                Comparison(
                    comparison_id=f"{model_key}_partial_verification_vs_all_three_fact_check",
                    family="partial_vs_all_three",
                    left=cond(
                        path,
                        f"{model_key} claim+verification on fact_check",
                        config_id=config_id,
                        scenario_id="claim_plain_plus_verification",
                        split="test_fact_check",
                    ),
                    right=cond(
                        path,
                        f"{model_key} all-three on fact_check",
                        config_id=config_id,
                        scenario_id="all_three_templates",
                        split="test_fact_check",
                    ),
                    note=(
                        "Tests whether adding only verification covers the held-out "
                        "fact_check template."
                    ),
                ),
            ]
        )
    return comparisons


def build_significance_audit(
    *,
    base_dir: Path,
    bootstrap_samples: int = 20_000,
    seed: int = 31,
) -> Dict[str, Any]:
    comparisons = default_comparisons(base_dir)
    paths = sorted(
        {condition.path for comp in comparisons for condition in (comp.left, comp.right)}
    )
    records_by_path = {path: read_jsonl(path) for path in paths}
    rows = [
        evaluate_comparison(
            comparison,
            records_by_path=records_by_path,
            bootstrap_samples=bootstrap_samples,
            seed=seed + offset * 3,
        )
        for offset, comparison in enumerate(comparisons)
    ]
    p_values = [float(row["paired_exact_sign_p"]) for row in rows]
    holm_values = holm_bonferroni(p_values)
    bh_values = benjamini_hochberg(p_values)
    for row, holm_value, bh_value in zip(rows, holm_values, bh_values):
        row["p_holm"] = float(holm_value)
        row["q_bh_fdr"] = float(bh_value)
    return {
        "base_dir": str(base_dir),
        "bootstrap_samples": int(bootstrap_samples),
        "seed": int(seed),
        "paired_unit": "semantic_id",
        "multiple_comparison_corrections": {
            "holm": "Holm-Bonferroni over all configured headline comparisons",
            "bh_fdr": "Benjamini-Hochberg over all configured headline comparisons",
        },
        "comparisons": rows,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_significance_audit(
        base_dir=Path(args.base_dir),
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    write_json(result, Path(args.output_json))
    write_markdown_report(result, Path(args.report_md))
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
