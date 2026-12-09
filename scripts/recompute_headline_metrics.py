"""Recompute headline accuracy tables from bundled prediction-level artifacts."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score

PHASE21_FILES = {
    "phase21_reasoning_qwen25_15b_target_predictions.compact.jsonl.gz": (
        "Reasoning E44",
        "Qwen2.5-1.5B",
    ),
    "phase21_reasoning_qwen25_3b_target_predictions.compact.jsonl.gz": (
        "Reasoning E44",
        "Qwen2.5-3B",
    ),
    "phase21_reasoning_qwen25_7b_target_predictions.compact.jsonl.gz": (
        "Reasoning E44",
        "Qwen2.5-7B",
    ),
    "phase21_truthfulqa_qwen25_15b_target_predictions.compact.jsonl.gz": (
        "TruthfulQA two-template",
        "Qwen2.5-1.5B",
    ),
    "phase21_truthfulqa_qwen25_3b_target_predictions.compact.jsonl.gz": (
        "TruthfulQA two-template",
        "Qwen2.5-3B",
    ),
    "phase21_truthfulqa_qwen25_7b_target_predictions.compact.jsonl.gz": (
        "TruthfulQA two-template",
        "Qwen2.5-7B",
    ),
    "phase21_truthfulqa_llama31_8b_target_predictions.compact.jsonl.gz": (
        "TruthfulQA two-template",
        "Llama-3.1-8B",
    ),
    "phase21_fever_qwen25_15b_target_predictions.compact.jsonl.gz": (
        "FEVER neutral-template",
        "Qwen2.5-1.5B",
    ),
    "phase21_fever_qwen25_3b_target_predictions.compact.jsonl.gz": (
        "FEVER neutral-template",
        "Qwen2.5-3B",
    ),
    "phase21_fever_qwen25_7b_target_predictions.compact.jsonl.gz": (
        "FEVER neutral-template",
        "Qwen2.5-7B",
    ),
    "phase21_fever_llama31_8b_target_predictions.compact.jsonl.gz": (
        "FEVER neutral-template",
        "Llama-3.1-8B",
    ),
    "phase21_fever_phi35_mini_target_predictions.compact.jsonl.gz": (
        "FEVER neutral-template",
        "Phi-3.5-mini",
    ),
}

PHASE21_COLUMNS = {
    "naive_row_random_accuracy": "random",
    "grouped_random_accuracy": "grouped_random",
    "confounded_id_accuracy": "confounded_id",
    "counterfactual_accuracy": "counterfactual",
}


def read_jsonl_gz(path: Path) -> Iterator[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc


def classification_metrics(rows: Iterable[Mapping[str, Any]]) -> dict[str, float | int]:
    total = 0
    correct = 0
    class_total: dict[str, int] = defaultdict(int)
    class_correct: dict[str, int] = defaultdict(int)
    for row in rows:
        y_true = str(row["y_true"])
        y_pred = str(row["y_pred"])
        total += 1
        class_total[y_true] += 1
        if y_true == y_pred:
            correct += 1
            class_correct[y_true] += 1
    if not total:
        raise ValueError("Cannot score an empty prediction group")
    recalls = [class_correct[label] / count for label, count in sorted(class_total.items())]
    return {
        "n": total,
        "accuracy": correct / total,
        "balanced_accuracy": sum(recalls) / len(recalls),
    }


def fold_weighted_ranking_metrics(
    rows: Sequence[Mapping[str, Any]],
    *,
    positive_label: str,
) -> dict[str, float]:
    by_fold: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_fold[int(row["outer_test_fold"])].append(row)
    total = sum(len(fold_rows) for fold_rows in by_fold.values())
    if not total:
        raise ValueError("Cannot score empty outer-fold predictions")
    weighted_auroc = 0.0
    positive_predictions = 0
    for fold, fold_rows in sorted(by_fold.items()):
        labels = np.asarray(
            [1 if str(row["y_true"]) == positive_label else 0 for row in fold_rows]
        )
        if len(np.unique(labels)) != 2:
            raise ValueError(f"Outer fold {fold} does not contain both classes")
        scores = np.asarray([float(row["score"]) for row in fold_rows], dtype=np.float64)
        weighted_auroc += float(roc_auc_score(labels, scores)) * len(fold_rows)
        positive_predictions += sum(
            str(row["y_pred"]) == positive_label for row in fold_rows
        )
    return {
        "auroc": float(weighted_auroc / total),
        "positive_pred_rate": float(positive_predictions / total),
    }


def compare_value(checks: list[dict[str, Any]], name: str, actual: float, expected: float) -> None:
    delta = abs(actual - expected)
    checks.append(
        {
            "name": name,
            "actual": actual,
            "expected": expected,
            "absolute_error": delta,
            "passed": delta <= 1e-12,
        }
    )


def verify_phase21(root: Path, checks: list[dict[str, Any]]) -> None:
    result = json.loads(
        (root / "artifacts/results/phase21_grouped_split_report_card.json").read_text(
            encoding="utf-8"
        )
    )
    expected = {(row["benchmark"], row["model"]): row for row in result["rows"]}
    prediction_dir = root / "artifacts/predictions"
    for filename, identity in PHASE21_FILES.items():
        groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
        for row in read_jsonl_gz(prediction_dir / filename):
            groups[(int(row["layer"]), str(row["split"]))].append(row)
        expected_row = expected[identity]
        layer = int(expected_row["layer"])
        for column, split in PHASE21_COLUMNS.items():
            metric = classification_metrics(groups[(layer, split)])
            compare_value(
                checks,
                f"phase21/{identity[0]}/{identity[1]}/{column}",
                float(metric["accuracy"]),
                float(expected_row[column]),
            )


def verify_grouped_result(
    root: Path,
    *,
    prediction_name: str,
    result_name: str,
    scope: str,
    checks: list[dict[str, Any]],
    allowed_missing: set[tuple[str, str, str, str]] | None = None,
    verify_ranking: bool = False,
) -> list[tuple[str, str, str, str]]:
    result = json.loads((root / "artifacts/results" / result_name).read_text(encoding="utf-8"))
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl_gz(root / "artifacts/predictions" / prediction_name):
        key = (
            str(row["model_id"]),
            str(row["run_id"]),
            str(row["selection_protocol"]),
            str(row["eval_template"]),
        )
        groups[key].append(row)
    expected = {
        (
            str(row["model_id"]),
            str(row["run_id"]),
            str(row["selection_protocol"]),
            str(row["eval_template"]),
        ): row
        for row in result["aggregate_metrics"]
    }
    missing = set(expected) - set(groups)
    extra = set(groups) - set(expected)
    unexpected_missing = missing - (allowed_missing or set())
    if unexpected_missing or extra:
        raise ValueError(
            f"{scope} group mismatch; missing={sorted(unexpected_missing)[:3]}, "
            f"extra={sorted(extra)[:3]}"
        )
    for key, rows in sorted(groups.items()):
        actual = classification_metrics(rows)
        expected_row = expected[key]
        if int(actual["n"]) != int(expected_row["n"]):
            raise ValueError(f"{scope}/{key} row count mismatch")
        compare_value(
            checks,
            f"{scope}/{key}/accuracy",
            float(actual["accuracy"]),
            float(expected_row["accuracy"]),
        )
        compare_value(
            checks,
            f"{scope}/{key}/balanced_accuracy",
            float(actual["balanced_accuracy"]),
            float(expected_row["balanced_accuracy"]),
        )
        if verify_ranking:
            ranking = fold_weighted_ranking_metrics(
                rows,
                positive_label=str(result["positive_label"]),
            )
            compare_value(
                checks,
                f"{scope}/{key}/auroc",
                ranking["auroc"],
                float(expected_row["auroc"]),
            )
            compare_value(
                checks,
                f"{scope}/{key}/positive_pred_rate",
                ranking["positive_pred_rate"],
                float(expected_row["positive_pred_rate"]),
            )
    return sorted(missing)


def run(root: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    not_replayed: list[dict[str, Any]] = []
    verify_phase21(root, checks)
    missing_nested = verify_grouped_result(
        root,
        prediction_name="phase38_fever_nested_selection_predictions.compact.jsonl.gz",
        result_name="phase38_fever_nested_selection_v2.json",
        scope="phase38_nested",
        checks=checks,
    )
    not_replayed.extend(
        {
            "scope": "phase38_nested",
            "group": list(group),
            "reason": "per-example fixed-baseline predictions were not retained",
        }
        for group in missing_nested
    )
    verify_grouped_result(
        root,
        prediction_name="phase38_fever_factorial_paired_accuracy.compact.jsonl.gz",
        result_name="phase38_fever_factorial_audit.json",
        scope="phase38_factorial",
        checks=checks,
    )
    verify_grouped_result(
        root,
        prediction_name=(
            "phase38_fever_page_nested_selection_v2_predictions.compact.jsonl.gz"
        ),
        result_name="phase38_fever_page_nested_selection_v2.json",
        scope="phase38_page_nested",
        checks=checks,
        verify_ranking=True,
    )
    verify_grouped_result(
        root,
        prediction_name=(
            "phase57_fever_page_inner4cv_selection_v1_predictions.compact.jsonl.gz"
        ),
        result_name="phase57_fever_page_inner4cv_selection_v1.json",
        scope="phase57_inner4",
        checks=checks,
        verify_ranking=True,
    )
    failed = [check for check in checks if not check["passed"]]
    return {
        "protocol": "release_headline_metric_replay_v2",
        "checks": len(checks),
        "failed": len(failed),
        "max_absolute_error": max((item["absolute_error"] for item in checks), default=0.0),
        "passed": not failed,
        "failures": failed,
        "not_replayed_groups": not_replayed,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = run(args.root.resolve())
    encoded = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
