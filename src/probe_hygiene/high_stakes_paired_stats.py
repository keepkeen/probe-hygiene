"""Paired default-versus-selected audit for high-stakes prediction JSONL files."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from probe_hygiene.high_stakes_validated_selection import tpr_at_fpr
from probe_hygiene.prediction_significance import (
    benjamini_hochberg,
    exact_two_sided_sign_p,
    holm_bonferroni,
    mcnemar_chi2_p,
)

POINT_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "auroc",
    "fpr",
    "fnr",
    "tpr_at_5pct_fpr",
    "pred_pos",
    "prior_tv",
)
BOOTSTRAP_METRICS = ("accuracy", "balanced_accuracy", "auroc", "fpr", "fnr")
BOOTSTRAP_TEST_METRICS = ("balanced_accuracy", "auroc", "fpr", "fnr")
HEADLINE_METRICS = ("accuracy", *BOOTSTRAP_TEST_METRICS)


@dataclass(frozen=True)
class PairedArrays:
    example_ids: Tuple[str, ...]
    source_families: Tuple[str, ...]
    y_true: np.ndarray
    default_pred: np.ndarray
    selected_pred: np.ndarray
    default_scores: np.ndarray
    selected_scores: np.ndarray


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object on line {line_number} of {path}")
            rows.append(row)
    return rows


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _required_text(row: Mapping[str, Any], key: str, context: str) -> str:
    value = row.get(key)
    if value is None or not str(value).strip():
        raise ValueError(f"Missing required {key!r} for {context}")
    return str(value)


def _strict_binary(value: Any, context: str) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number) and number in (0.0, 1.0):
            return int(number)
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "positive", "high_stakes"}:
        return 1
    if normalized in {"0", "false", "no", "negative", "low_stakes"}:
        return 0
    raise ValueError(f"Expected a binary value for {context}, got {value!r}")


def _binary_field(
    row: Mapping[str, Any],
    *,
    binary_key: str,
    label_key: str,
    positive_label: str,
    context: str,
) -> int:
    if row.get(binary_key) is not None:
        return _strict_binary(row[binary_key], f"{context}.{binary_key}")
    if row.get(label_key) is None:
        raise ValueError(f"Missing {binary_key!r} or {label_key!r} for {context}")
    value = row[label_key]
    if isinstance(value, (bool, int, float)):
        return _strict_binary(value, f"{context}.{label_key}")
    label = str(value).strip()
    if not label:
        raise ValueError(f"Empty label for {context}.{label_key}")
    return int(label == positive_label)


def _score(row: Mapping[str, Any], context: str) -> float:
    value = row.get("score")
    if value is None or isinstance(value, bool):
        raise ValueError(f"Missing or invalid 'score' for {context}")
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid score for {context}: {value!r}") from exc
    if not math.isfinite(score):
        raise ValueError(f"Non-finite score for {context}: {value!r}")
    return score


def _index_config_rows(
    rows: Sequence[Mapping[str, Any]], config_id: str
) -> Dict[str, Dict[str, Mapping[str, Any]]]:
    indexed: DefaultDict[str, Dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row_number, row in enumerate(rows, start=1):
        if str(row.get("config_id")) != config_id:
            continue
        context = f"config_id={config_id!r} row {row_number}"
        split = _required_text(row, "split", context)
        example_id = _required_text(row, "example_id", context)
        if example_id in indexed[split]:
            raise ValueError(
                f"Duplicate prediction for config_id={config_id!r}, split={split!r}, "
                f"example_id={example_id!r}"
            )
        indexed[split][example_id] = row
    return dict(indexed)


def _aligned_split(
    *,
    split: str,
    default_rows: Mapping[str, Mapping[str, Any]],
    selected_rows: Mapping[str, Mapping[str, Any]],
    positive_label: str,
) -> PairedArrays:
    default_ids = set(default_rows)
    selected_ids = set(selected_rows)
    if default_ids != selected_ids:
        missing_selected = sorted(default_ids - selected_ids)
        missing_default = sorted(selected_ids - default_ids)
        raise ValueError(
            f"Unpaired example_id sets for split={split!r}: "
            f"missing selected={missing_selected[:5]!r} ({len(missing_selected)} total), "
            f"missing default={missing_default[:5]!r} ({len(missing_default)} total)"
        )
    if not default_ids:
        raise ValueError(f"No paired rows for split={split!r}")

    example_ids = tuple(sorted(default_ids))
    sources: List[str] = []
    y_true: List[int] = []
    default_pred: List[int] = []
    selected_pred: List[int] = []
    default_scores: List[float] = []
    selected_scores: List[float] = []
    for example_id in example_ids:
        default_row = default_rows[example_id]
        selected_row = selected_rows[example_id]
        context = f"split={split!r}, example_id={example_id!r}"
        default_source = _required_text(default_row, "source_family", f"default {context}")
        selected_source = _required_text(selected_row, "source_family", f"selected {context}")
        if default_source != selected_source:
            raise ValueError(
                f"source_family mismatch for {context}: "
                f"default={default_source!r}, selected={selected_source!r}"
            )
        default_y = _binary_field(
            default_row,
            binary_key="y_true_binary",
            label_key="y_true",
            positive_label=positive_label,
            context=f"default {context}",
        )
        selected_y = _binary_field(
            selected_row,
            binary_key="y_true_binary",
            label_key="y_true",
            positive_label=positive_label,
            context=f"selected {context}",
        )
        if default_y != selected_y:
            raise ValueError(
                f"y_true mismatch for {context}: default={default_y}, selected={selected_y}"
            )
        sources.append(default_source)
        y_true.append(default_y)
        default_pred.append(
            _binary_field(
                default_row,
                binary_key="y_pred_binary",
                label_key="y_pred",
                positive_label=positive_label,
                context=f"default {context}",
            )
        )
        selected_pred.append(
            _binary_field(
                selected_row,
                binary_key="y_pred_binary",
                label_key="y_pred",
                positive_label=positive_label,
                context=f"selected {context}",
            )
        )
        default_scores.append(_score(default_row, f"default {context}"))
        selected_scores.append(_score(selected_row, f"selected {context}"))

    return PairedArrays(
        example_ids=example_ids,
        source_families=tuple(sources),
        y_true=np.asarray(y_true, dtype=np.int64),
        default_pred=np.asarray(default_pred, dtype=np.int64),
        selected_pred=np.asarray(selected_pred, dtype=np.int64),
        default_scores=np.asarray(default_scores, dtype=np.float64),
        selected_scores=np.asarray(selected_scores, dtype=np.float64),
    )


def _core_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    positives = int(np.sum(y_true == 1))
    negatives = int(np.sum(y_true == 0))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    accuracy = float(np.mean(y_pred == y_true))
    if positives and negatives:
        tpr = 1.0 - (fn / positives)
        tnr = 1.0 - (fp / negatives)
        balanced_accuracy = 0.5 * (tpr + tnr)
        auroc = float(roc_auc_score(y_true, scores))
    else:
        balanced_accuracy = float("nan")
        auroc = float("nan")
    return {
        "accuracy": accuracy,
        "balanced_accuracy": float(balanced_accuracy),
        "auroc": auroc,
        "fpr": float(fp / negatives) if negatives else float("nan"),
        "fnr": float(fn / positives) if positives else float("nan"),
    }


def _point_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    metrics = _core_metrics(y_true, y_pred, scores)
    pred_pos = float(np.mean(y_pred))
    positive_rate = float(np.mean(y_true))
    metrics.update(
        {
            "tpr_at_5pct_fpr": (
                float(tpr_at_fpr(y_true, scores, 0.05))
                if len(set(y_true.tolist())) == 2
                else float("nan")
            ),
            "pred_pos": pred_pos,
            "prior_tv": float(abs(pred_pos - positive_rate)),
        }
    )
    return metrics


def _number_or_none(value: float) -> Optional[float]:
    return float(value) if math.isfinite(float(value)) else None


def _derived_seed(seed: int, *parts: str) -> int:
    payload = "\x1f".join((str(seed), *parts)).encode("utf-8")
    offset = int.from_bytes(hashlib.sha256(payload).digest()[:8], byteorder="big")
    return (int(seed) + offset) % (2**63 - 1)


def _ci(values: np.ndarray) -> Optional[List[float]]:
    finite = values[np.isfinite(values)]
    if not len(finite):
        return None
    low, high = np.quantile(finite, [0.025, 0.975])
    return [float(low), float(high)]


def _paired_bootstrap(pairs: PairedArrays, *, samples: int, seed: int) -> Dict[str, Dict[str, Any]]:
    default_draws = {
        metric: np.full(samples, np.nan, dtype=np.float64) for metric in BOOTSTRAP_METRICS
    }
    selected_draws = {
        metric: np.full(samples, np.nan, dtype=np.float64) for metric in BOOTSTRAP_METRICS
    }
    rng = np.random.default_rng(seed)
    next_sample = 0
    batch_size = min(256, samples)
    while next_sample < samples:
        current_batch = min(batch_size, samples - next_sample)
        draws = rng.integers(0, len(pairs.y_true), size=(current_batch, len(pairs.y_true)))
        for batch_index in range(current_batch):
            draw = draws[batch_index]
            default_metrics = _core_metrics(
                pairs.y_true[draw], pairs.default_pred[draw], pairs.default_scores[draw]
            )
            selected_metrics = _core_metrics(
                pairs.y_true[draw], pairs.selected_pred[draw], pairs.selected_scores[draw]
            )
            sample_index = next_sample + batch_index
            for metric in BOOTSTRAP_METRICS:
                default_draws[metric][sample_index] = default_metrics[metric]
                selected_draws[metric][sample_index] = selected_metrics[metric]
        next_sample += current_batch

    default_points = _core_metrics(pairs.y_true, pairs.default_pred, pairs.default_scores)
    selected_points = _core_metrics(pairs.y_true, pairs.selected_pred, pairs.selected_scores)
    output: Dict[str, Dict[str, Any]] = {}
    for metric in BOOTSTRAP_METRICS:
        valid = np.isfinite(default_draws[metric]) & np.isfinite(selected_draws[metric])
        default_valid = default_draws[metric][valid]
        selected_valid = selected_draws[metric][valid]
        delta_valid = selected_valid - default_valid
        default_point = default_points[metric]
        selected_point = selected_points[metric]
        observed_delta = selected_point - default_point
        p_value: Optional[float] = None
        if len(delta_valid) and math.isfinite(observed_delta):
            centered = delta_valid - observed_delta
            extreme = int(np.sum(np.abs(centered) + 1e-15 >= abs(observed_delta)))
            p_value = float((extreme + 1) / (len(delta_valid) + 1))
        output[metric] = {
            "default": _ci(default_valid),
            "selected": _ci(selected_valid),
            "delta": _ci(delta_valid),
            "valid_samples": int(len(delta_valid)),
            "two_sided_p": p_value,
        }
    return output


def _hard_correctness(pairs: PairedArrays) -> Dict[str, Any]:
    default_correct = pairs.default_pred == pairs.y_true
    selected_correct = pairs.selected_pred == pairs.y_true
    default_only, selected_only, chi2, mcnemar_p = mcnemar_chi2_p(default_correct, selected_correct)
    sign_p = exact_two_sided_sign_p(default_only, selected_only)
    return {
        "both_correct": int(np.sum(default_correct & selected_correct)),
        "default_only_correct": int(default_only),
        "selected_only_correct": int(selected_only),
        "both_wrong": int(np.sum(~default_correct & ~selected_correct)),
        "improved": int(selected_only),
        "worsened": int(default_only),
        "tied": int(np.sum(default_correct == selected_correct)),
        "mcnemar": {
            "chi2_continuity": float(chi2),
            "p_approx": float(mcnemar_p),
        },
        "exact_sign": {
            "discordant_pairs": int(default_only + selected_only),
            "p_two_sided": float(sign_p),
        },
    }


def _metric_results(
    pairs: PairedArrays, *, bootstrap_samples: int, seed: int
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    default_points = _point_metrics(pairs.y_true, pairs.default_pred, pairs.default_scores)
    selected_points = _point_metrics(pairs.y_true, pairs.selected_pred, pairs.selected_scores)
    bootstrap = _paired_bootstrap(pairs, samples=bootstrap_samples, seed=seed)
    hard_correctness = _hard_correctness(pairs)
    metrics: Dict[str, Dict[str, Any]] = {}
    for metric in POINT_METRICS:
        default_value = _number_or_none(default_points[metric])
        selected_value = _number_or_none(selected_points[metric])
        delta = (
            float(selected_value - default_value)
            if default_value is not None and selected_value is not None
            else None
        )
        row: Dict[str, Any] = {
            "default": default_value,
            "selected": selected_value,
            "delta": delta,
        }
        if metric in bootstrap:
            row["bootstrap_95"] = {
                "default": bootstrap[metric]["default"],
                "selected": bootstrap[metric]["selected"],
                "delta": bootstrap[metric]["delta"],
                "valid_samples": bootstrap[metric]["valid_samples"],
            }
        if metric in BOOTSTRAP_TEST_METRICS:
            row["paired_test"] = {
                "method": "paired_bootstrap_two_sided_centered_null",
                "p_raw": bootstrap[metric]["two_sided_p"],
            }
        metrics[metric] = row
    metrics["accuracy"]["paired_test"] = {
        "method": "exact_sign_on_discordant_correctness",
        "p_raw": hard_correctness["exact_sign"]["p_two_sided"],
    }
    return metrics, hard_correctness


def _subset(pairs: PairedArrays, positions: np.ndarray) -> PairedArrays:
    return PairedArrays(
        example_ids=tuple(pairs.example_ids[int(index)] for index in positions),
        source_families=tuple(pairs.source_families[int(index)] for index in positions),
        y_true=pairs.y_true[positions],
        default_pred=pairs.default_pred[positions],
        selected_pred=pairs.selected_pred[positions],
        default_scores=pairs.default_scores[positions],
        selected_scores=pairs.selected_scores[positions],
    )


def _source_results(
    pairs: PairedArrays,
    *,
    split: str,
    bootstrap_samples: int,
    seed: int,
    main_group_min_n: int,
) -> List[Dict[str, Any]]:
    grouped: DefaultDict[str, List[int]] = defaultdict(list)
    for index, source in enumerate(pairs.source_families):
        grouped[source].append(index)
    output: List[Dict[str, Any]] = []
    for source, indices in sorted(grouped.items()):
        source_pairs = _subset(pairs, np.asarray(indices, dtype=np.int64))
        metrics, hard_correctness = _metric_results(
            source_pairs,
            bootstrap_samples=bootstrap_samples,
            seed=_derived_seed(seed, split, source),
        )
        eligible = len(indices) >= main_group_min_n
        output.append(
            {
                "source_family": source,
                "n": int(len(indices)),
                "positive_rate": float(np.mean(source_pairs.y_true)),
                "analysis_scope": "exploratory",
                "main_group_min_n": int(main_group_min_n),
                "stable_for_main_claim": bool(eligible),
                "claim_status": ("eligible_main_group" if eligible else "exploratory_only_small_n"),
                "stability_note": (
                    "Meets the main-group size threshold; source analysis remains exploratory."
                    if eligible
                    else "Below the main-group size threshold; do not make a stable claim."
                ),
                "multiplicity_adjusted": False,
                "metrics": metrics,
                "hard_correctness": hard_correctness,
            }
        )
    return output


def _apply_headline_multiplicity(result: Dict[str, Any]) -> None:
    test_refs: List[Tuple[str, str, Dict[str, Any]]] = []
    for split_row in result["splits"]:
        for metric in HEADLINE_METRICS:
            test = split_row["metrics"][metric]["paired_test"]
            if test.get("p_raw") is not None:
                test_refs.append((split_row["split"], metric, test))
    raw_p = [float(test["p_raw"]) for _, _, test in test_refs]
    holm = holm_bonferroni(raw_p)
    bh = benjamini_hochberg(raw_p)
    headline_tests: List[Dict[str, Any]] = []
    for index, (split, metric, test) in enumerate(test_refs):
        test["p_holm"] = float(holm[index])
        test["q_bh_fdr"] = float(bh[index])
        headline_tests.append(
            {
                "split": split,
                "metric": metric,
                "method": test["method"],
                "p_raw": float(test["p_raw"]),
                "p_holm": float(holm[index]),
                "q_bh_fdr": float(bh[index]),
            }
        )
    result["headline_tests"] = headline_tests
    result["multiplicity"] = {
        "family": "all available headline split-by-metric tests",
        "metrics": list(HEADLINE_METRICS),
        "num_tests": int(len(headline_tests)),
        "holm": "Holm-Bonferroni family-wise error correction",
        "bh": "Benjamini-Hochberg false discovery rate correction",
        "source_level_tests_included": False,
    }


def build_paired_audit(
    *,
    predictions_path: Path,
    default_config_id: str,
    selected_config_id: str,
    splits: Optional[Sequence[str]] = None,
    bootstrap_samples: int = 10_000,
    seed: int = 35,
    main_group_min_n: int = 100,
    positive_label: str = "high_stakes",
) -> Dict[str, Any]:
    if default_config_id == selected_config_id:
        raise ValueError("default_config_id and selected_config_id must differ")
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    if main_group_min_n <= 0:
        raise ValueError("main_group_min_n must be positive")
    if not positive_label:
        raise ValueError("positive_label must be non-empty")

    rows = read_jsonl(predictions_path)
    default_index = _index_config_rows(rows, default_config_id)
    selected_index = _index_config_rows(rows, selected_config_id)
    if not default_index:
        raise ValueError(f"No rows found for default config_id={default_config_id!r}")
    if not selected_index:
        raise ValueError(f"No rows found for selected config_id={selected_config_id!r}")

    if splits is None:
        selected_splits = sorted(set(default_index) | set(selected_index))
    else:
        selected_splits = []
        for split in splits:
            normalized = str(split).strip()
            if normalized and normalized not in selected_splits:
                selected_splits.append(normalized)
    if not selected_splits:
        raise ValueError("At least one split is required")

    split_results: List[Dict[str, Any]] = []
    for split in selected_splits:
        pairs = _aligned_split(
            split=split,
            default_rows=default_index.get(split, {}),
            selected_rows=selected_index.get(split, {}),
            positive_label=positive_label,
        )
        metrics, hard_correctness = _metric_results(
            pairs,
            bootstrap_samples=bootstrap_samples,
            seed=_derived_seed(seed, split, "headline"),
        )
        split_results.append(
            {
                "split": split,
                "paired_unit": "example_id",
                "paired_n": int(len(pairs.example_ids)),
                "positive_rate": float(np.mean(pairs.y_true)),
                "metrics": metrics,
                "hard_correctness": hard_correctness,
                "source_family": _source_results(
                    pairs,
                    split=split,
                    bootstrap_samples=bootstrap_samples,
                    seed=seed,
                    main_group_min_n=main_group_min_n,
                ),
            }
        )

    result: Dict[str, Any] = {
        "audit": "high_stakes_default_vs_selected_paired_stats",
        "predictions": str(predictions_path),
        "default_config_id": default_config_id,
        "selected_config_id": selected_config_id,
        "paired_unit": "example_id",
        "delta_direction": "selected_minus_default",
        "positive_label": positive_label,
        "bootstrap": {
            "samples": int(bootstrap_samples),
            "seed": int(seed),
            "ci": "paired example-level percentile bootstrap 95% interval",
            "two_sided_p": "paired bootstrap centered-null test with plus-one correction",
        },
        "source_analysis": {
            "scope": "exploratory",
            "main_group_min_n": int(main_group_min_n),
            "small_group_claim_rule": "no stable claim below main_group_min_n",
        },
        "splits": split_results,
    }
    _apply_headline_multiplicity(result)
    return result


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    number = float(value)
    if 0.0 < number < 0.001:
        return "<0.001"
    return f"{number:.3f}"


def _fmt_estimate(metric: Mapping[str, Any], condition: str) -> str:
    point = _fmt(metric.get(condition))
    ci = metric.get("bootstrap_95", {}).get(condition)
    if not ci:
        return point
    return f"{point} [{_fmt(ci[0])}, {_fmt(ci[1])}]"


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    source_info = result["source_analysis"]
    bootstrap = result["bootstrap"]
    lines = [
        "# High-Stakes Default vs Selected Paired Audit",
        "",
        f"- Predictions: `{result['predictions']}`",
        f"- Default config: `{result['default_config_id']}`",
        f"- Selected config: `{result['selected_config_id']}`",
        "- Paired unit: `example_id`; every split requires exactly matching ID sets.",
        "- Delta direction: selected minus default.",
        f"- Paired bootstrap samples: {bootstrap['samples']}.",
        (
            "- Accuracy inference uses McNemar plus an exact sign test; balanced accuracy, "
            "AUROC, FPR, and FNR use paired-bootstrap two-sided tests."
        ),
        "- Holm and BH corrections cover all available headline split-by-metric tests.",
        (
            "- Source-family results are exploratory. Groups below "
            f"n={source_info['main_group_min_n']} do not support stable claims."
        ),
        "",
        "## Headline Metrics",
        "",
        "| split | metric | default (95% CI) | selected (95% CI) | delta (95% CI) | "
        "raw p | Holm p | BH q |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split_row in result["splits"]:
        for metric_name in HEADLINE_METRICS:
            metric = split_row["metrics"][metric_name]
            test = metric["paired_test"]
            lines.append(
                "| {split} | {metric} | {default} | {selected} | {delta} | {raw} | "
                "{holm} | {bh} |".format(
                    split=split_row["split"],
                    metric=metric_name,
                    default=_fmt_estimate(metric, "default"),
                    selected=_fmt_estimate(metric, "selected"),
                    delta=_fmt_estimate(metric, "delta"),
                    raw=_fmt(test.get("p_raw")),
                    holm=_fmt(test.get("p_holm")),
                    bh=_fmt(test.get("q_bh_fdr")),
                )
            )

    lines.extend(
        [
            "",
            "## Operating Points",
            "",
            "| split | n | condition | accuracy | balanced accuracy | AUROC | FPR | FNR | "
            "TPR@5%FPR | pred_pos | prior-TV |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for split_row in result["splits"]:
        for condition in ("default", "selected"):
            metrics = split_row["metrics"]
            lines.append(
                "| {split} | {n} | {condition} | {accuracy} | {bacc} | {auroc} | {fpr} | "
                "{fnr} | {tpr5} | {pred_pos} | {prior_tv} |".format(
                    split=split_row["split"],
                    n=split_row["paired_n"],
                    condition=condition,
                    accuracy=_fmt(metrics["accuracy"][condition]),
                    bacc=_fmt(metrics["balanced_accuracy"][condition]),
                    auroc=_fmt(metrics["auroc"][condition]),
                    fpr=_fmt(metrics["fpr"][condition]),
                    fnr=_fmt(metrics["fnr"][condition]),
                    tpr5=_fmt(metrics["tpr_at_5pct_fpr"][condition]),
                    pred_pos=_fmt(metrics["pred_pos"][condition]),
                    prior_tv=_fmt(metrics["prior_tv"][condition]),
                )
            )

    lines.extend(
        [
            "",
            "## Hard Correctness",
            "",
            "| split | improved | worsened | tied | McNemar p | exact sign p |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for split_row in result["splits"]:
        hard = split_row["hard_correctness"]
        lines.append(
            "| {split} | {improved} | {worsened} | {tied} | {mcnemar} | {sign} |".format(
                split=split_row["split"],
                improved=hard["improved"],
                worsened=hard["worsened"],
                tied=hard["tied"],
                mcnemar=_fmt(hard["mcnemar"]["p_approx"]),
                sign=_fmt(hard["exact_sign"]["p_two_sided"]),
            )
        )

    lines.extend(
        [
            "",
            "## Exploratory Source-Family Metrics",
            "",
            (
                "All source-family estimates are exploratory. `small-n` rows are below the "
                "main-group threshold and must not be used for stable claims."
            ),
            "",
            "| split | source | n | status | metric | default (95% CI) | selected (95% CI) | "
            "delta (95% CI) |",
            "| --- | --- | ---: | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for split_row in result["splits"]:
        for source_row in split_row["source_family"]:
            status = "main-group" if source_row["stable_for_main_claim"] else "small-n"
            for metric_name in BOOTSTRAP_METRICS:
                metric = source_row["metrics"][metric_name]
                lines.append(
                    "| {split} | {source} | {n} | {status} | {metric} | {default} | "
                    "{selected} | {delta} |".format(
                        split=split_row["split"],
                        source=source_row["source_family"],
                        n=source_row["n"],
                        status=status,
                        metric=metric_name,
                        default=_fmt_estimate(metric, "default"),
                        selected=_fmt_estimate(metric, "selected"),
                        delta=_fmt_estimate(metric, "delta"),
                    )
                )

    lines.extend(
        [
            "",
            "### Source Operating Points",
            "",
            "| split | source | n | TPR@5 default/selected | pred_pos default/selected | "
            "prior-TV default/selected |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for split_row in result["splits"]:
        for source_row in split_row["source_family"]:
            metrics = source_row["metrics"]
            lines.append(
                "| {split} | {source} | {n} | {tpr_default}/{tpr_selected} | "
                "{pred_default}/{pred_selected} | {tv_default}/{tv_selected} |".format(
                    split=split_row["split"],
                    source=source_row["source_family"],
                    n=source_row["n"],
                    tpr_default=_fmt(metrics["tpr_at_5pct_fpr"]["default"]),
                    tpr_selected=_fmt(metrics["tpr_at_5pct_fpr"]["selected"]),
                    pred_default=_fmt(metrics["pred_pos"]["default"]),
                    pred_selected=_fmt(metrics["pred_pos"]["selected"]),
                    tv_default=_fmt(metrics["prior_tv"]["default"]),
                    tv_selected=_fmt(metrics["prior_tv"]["selected"]),
                )
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_csv(value: Optional[str]) -> Optional[List[str]]:
    if value is None:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--default-config-id", required=True)
    parser.add_argument("--selected-config-id", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    parser.add_argument("--splits", help="Comma-separated split names; defaults to all splits.")
    parser.add_argument("--positive-label", default="high_stakes")
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=35)
    parser.add_argument("--main-group-min-n", type=int, default=100)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_paired_audit(
        predictions_path=Path(args.predictions),
        default_config_id=args.default_config_id,
        selected_config_id=args.selected_config_id,
        splits=_parse_csv(args.splits),
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
        main_group_min_n=args.main_group_min_n,
        positive_label=args.positive_label,
    )
    write_json(result, Path(args.output_json))
    write_markdown_report(result, Path(args.report_md))
    if not args.quiet:
        summary = {
            "splits": [row["split"] for row in result["splits"]],
            "paired_unit": result["paired_unit"],
            "headline_tests": result["headline_tests"],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
