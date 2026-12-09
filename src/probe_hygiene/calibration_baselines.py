"""Calibration baselines for FEVER threshold-margin prediction exports."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)

DEFAULT_TEST_SPLITS = ["id_test", "cf_test", "unseen_template_test"]


def parse_csv(value: str) -> List[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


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


def unique_score_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Drop duplicated threshold-protocol rows, keeping the raw score once per example."""
    selected: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for row in rows:
        key = (
            str(row.get("config_id")),
            str(row.get("split")),
            str(row.get("semantic_id") or row.get("example_id") or row.get("row_index")),
        )
        if key not in selected or str(row.get("threshold_protocol")) == "fixed_zero":
            selected[key] = dict(row)
    return list(selected.values())


def rows_for(
    rows: Sequence[Mapping[str, Any]],
    *,
    config_id: str,
    split: str,
) -> List[Dict[str, Any]]:
    return [
        dict(row)
        for row in rows
        if str(row.get("config_id")) == str(config_id) and str(row.get("split")) == split
    ]


def calibration_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    config_id: str,
    calibration_split: str,
) -> List[Dict[str, Any]]:
    if calibration_split == "mixed_validation":
        return rows_for(rows, config_id=config_id, split="id_validation") + rows_for(
            rows, config_id=config_id, split="cf_validation"
        )
    return rows_for(rows, config_id=config_id, split=calibration_split)


def binary_labels(rows: Sequence[Mapping[str, Any]], positive_label: str) -> np.ndarray:
    return np.asarray(
        [1 if str(row.get("y_true")) == str(positive_label) else 0 for row in rows],
        dtype=np.int64,
    )


def scores_for(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return np.asarray([float(row.get("score", 0.0)) for row in rows], dtype=np.float64)


def best_balanced_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    thresholds = np.r_[np.inf, np.unique(scores)[::-1], -np.inf]
    best_threshold = 0.0
    best_score = -1.0
    for threshold in thresholds:
        pred = (scores >= threshold).astype(np.int64)
        score = float(balanced_accuracy_score(y, pred))
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def sigmoid(scores: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(scores, -40.0, 40.0)))


def ece_binary(y_true: np.ndarray, probs: np.ndarray, *, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y_true)
    if total == 0:
        return float("nan")
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (probs >= low) & (probs <= high) if high == 1.0 else (probs >= low) & (probs < high)
        if not np.any(mask):
            continue
        confidence = float(np.mean(probs[mask]))
        accuracy = float(np.mean(y_true[mask]))
        error += float(np.sum(mask) / total) * abs(confidence - accuracy)
    return error


def tv_from_train(train_labels: Sequence[str], pred_labels: Sequence[str]) -> float:
    train_counts = Counter(str(item) for item in train_labels)
    pred_counts = Counter(str(item) for item in pred_labels)
    labels = sorted(set(train_counts) | set(pred_counts))
    train_total = max(sum(train_counts.values()), 1)
    pred_total = max(sum(pred_counts.values()), 1)
    return 0.5 * sum(
        abs(train_counts.get(label, 0) / train_total - pred_counts.get(label, 0) / pred_total)
        for label in labels
    )


def metric_row(
    *,
    config_id: str,
    method: str,
    split: str,
    rows: Sequence[Mapping[str, Any]],
    y_pred_binary: np.ndarray,
    eval_scores: np.ndarray,
    eval_probs: np.ndarray,
    positive_label: str,
    negative_label: str,
    train_labels: Sequence[str],
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    y_true_binary = binary_labels(rows, positive_label)
    y_pred = [
        positive_label if int(item) == 1 else negative_label
        for item in y_pred_binary
    ]
    pred_counts = {
        positive_label: int(np.sum(y_pred_binary == 1)),
        negative_label: int(np.sum(y_pred_binary == 0)),
    }
    majority = Counter(y_pred).most_common(1)[0] if y_pred else (None, 0)
    out = {
        "config_id": config_id,
        "method": method,
        "split": split,
        "n": int(len(rows)),
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true_binary, y_pred_binary)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_binary, y_pred_binary)),
        "macro_f1": float(f1_score(y_true_binary, y_pred_binary, average="macro")),
        "predicted_counts": pred_counts,
        "predicted_majority_class": majority[0],
        "predicted_majority_rate": float(majority[1] / len(y_pred)) if y_pred else None,
        "predicted_positive_rate": float(np.mean(y_pred_binary)) if len(y_pred_binary) else None,
        "prior_shift_tv_from_train": tv_from_train(train_labels, y_pred),
    }
    if len(set(y_true_binary.tolist())) == 2:
        out["auroc"] = float(roc_auc_score(y_true_binary, eval_scores))
        out["auprc"] = float(average_precision_score(y_true_binary, eval_scores))
        clipped = np.clip(eval_probs, 0.0, 1.0)
        out["brier"] = float(brier_score_loss(y_true_binary, clipped))
        out["ece"] = ece_binary(y_true_binary, clipped)
    else:
        out["auroc"] = None
        out["auprc"] = None
        out["brier"] = None
        out["ece"] = None
    return out


def template_thresholds(
    rows: Sequence[Mapping[str, Any]],
    *,
    positive_label: str,
) -> Tuple[float, Dict[str, float]]:
    y = binary_labels(rows, positive_label)
    scores = scores_for(rows)
    global_threshold = best_balanced_threshold(y, scores)
    grouped: DefaultDict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("template_id", "unknown"))].append(dict(row))
    thresholds: Dict[str, float] = {}
    for template, group_rows in grouped.items():
        if len({str(row.get("y_true")) for row in group_rows}) < 2:
            thresholds[template] = global_threshold
        else:
            thresholds[template] = best_balanced_threshold(
                binary_labels(group_rows, positive_label),
                scores_for(group_rows),
            )
    return global_threshold, thresholds


def evaluate_threshold_method(
    *,
    config_id: str,
    method: str,
    eval_rows: Sequence[Mapping[str, Any]],
    positive_label: str,
    negative_label: str,
    train_labels: Sequence[str],
    threshold: float,
) -> Dict[str, Any]:
    scores = scores_for(eval_rows)
    pred = (scores >= threshold).astype(np.int64)
    return metric_row(
        config_id=config_id,
        method=method,
        split=str(eval_rows[0].get("split")) if eval_rows else "unknown",
        rows=eval_rows,
        y_pred_binary=pred,
        eval_scores=scores,
        eval_probs=sigmoid(scores),
        positive_label=positive_label,
        negative_label=negative_label,
        train_labels=train_labels,
        threshold=threshold,
    )


def build_calibration_baselines(
    *,
    predictions: Path,
    output_json: Path,
    report_md: Optional[Path],
    config_ids: Optional[Sequence[str]],
    calibration_splits: Sequence[str],
    test_splits: Sequence[str],
    positive_label: str,
    seed: int = 13,
) -> Dict[str, Any]:
    rows = unique_score_rows(read_jsonl(predictions))
    all_config_ids = sorted({str(row.get("config_id")) for row in rows})
    selected_configs = [str(item) for item in config_ids] if config_ids else all_config_ids
    result_rows: List[Dict[str, Any]] = []
    for config_id in selected_configs:
        train_rows = rows_for(rows, config_id=config_id, split="train")
        train_labels = [str(row.get("y_true")) for row in train_rows]
        negative_labels = sorted({label for label in train_labels if label != positive_label})
        negative_label = negative_labels[0] if negative_labels else f"not_{positive_label}"
        for split in test_splits:
            eval_rows = rows_for(rows, config_id=config_id, split=split)
            if not eval_rows:
                continue
            result_rows.append(
                evaluate_threshold_method(
                    config_id=config_id,
                    method="fixed_zero",
                    eval_rows=eval_rows,
                    positive_label=positive_label,
                    negative_label=negative_label,
                    train_labels=train_labels,
                    threshold=0.0,
                )
            )
        for calibration_split in calibration_splits:
            cal_rows = calibration_rows(
                rows,
                config_id=config_id,
                calibration_split=calibration_split,
            )
            if not cal_rows:
                continue
            cal_y = binary_labels(cal_rows, positive_label)
            cal_scores = scores_for(cal_rows)
            threshold = best_balanced_threshold(cal_y, cal_scores)
            for split in test_splits:
                eval_rows = rows_for(rows, config_id=config_id, split=split)
                if not eval_rows:
                    continue
                result_rows.append(
                    evaluate_threshold_method(
                        config_id=config_id,
                        method=f"threshold_{calibration_split}",
                        eval_rows=eval_rows,
                        positive_label=positive_label,
                        negative_label=negative_label,
                        train_labels=train_labels,
                        threshold=threshold,
                    )
                )
            global_threshold, thresholds = template_thresholds(
                cal_rows,
                positive_label=positive_label,
            )
            for split in test_splits:
                eval_rows = rows_for(rows, config_id=config_id, split=split)
                if not eval_rows:
                    continue
                scores = scores_for(eval_rows)
                pred = np.asarray(
                    [
                        scores[pos]
                        >= thresholds.get(str(row.get("template_id", "unknown")), global_threshold)
                        for pos, row in enumerate(eval_rows)
                    ],
                    dtype=np.int64,
                )
                result_rows.append(
                    metric_row(
                        config_id=config_id,
                        method=f"template_threshold_{calibration_split}",
                        split=split,
                        rows=eval_rows,
                        y_pred_binary=pred,
                        eval_scores=scores,
                        eval_probs=sigmoid(scores),
                        positive_label=positive_label,
                        negative_label=negative_label,
                        train_labels=train_labels,
                        threshold=None,
                    )
                )

            platt = LogisticRegression(random_state=seed, max_iter=5000)
            platt.fit(cal_scores.reshape(-1, 1), cal_y)
            isotonic = IsotonicRegression(out_of_bounds="clip")
            isotonic.fit(cal_scores, cal_y)
            for split in test_splits:
                eval_rows = rows_for(rows, config_id=config_id, split=split)
                if not eval_rows:
                    continue
                scores = scores_for(eval_rows)
                platt_probs = platt.predict_proba(scores.reshape(-1, 1))[:, 1]
                result_rows.append(
                    metric_row(
                        config_id=config_id,
                        method=f"platt_{calibration_split}",
                        split=split,
                        rows=eval_rows,
                        y_pred_binary=(platt_probs >= 0.5).astype(np.int64),
                        eval_scores=platt_probs,
                        eval_probs=platt_probs,
                        positive_label=positive_label,
                        negative_label=negative_label,
                        train_labels=train_labels,
                    )
                )
                iso_probs = np.asarray(isotonic.predict(scores), dtype=np.float64)
                result_rows.append(
                    metric_row(
                        config_id=config_id,
                        method=f"isotonic_{calibration_split}",
                        split=split,
                        rows=eval_rows,
                        y_pred_binary=(iso_probs >= 0.5).astype(np.int64),
                        eval_scores=iso_probs,
                        eval_probs=iso_probs,
                        positive_label=positive_label,
                        negative_label=negative_label,
                        train_labels=train_labels,
                    )
                )
    result = {
        "predictions": str(predictions),
        "config_ids": selected_configs,
        "calibration_splits": list(calibration_splits),
        "test_splits": list(test_splits),
        "positive_label": positive_label,
        "seed": int(seed),
        "rows": result_rows,
    }
    write_json(result, output_json)
    if report_md is not None:
        write_markdown(result, report_md)
    return result


def fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.3f}"
    return str(value)


def write_markdown(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# FEVER Calibration Baselines",
        "",
        f"- Predictions: `{result['predictions']}`",
        f"- Configs: `{result['config_ids']}`",
        f"- Calibration splits: `{result['calibration_splits']}`",
        "",
        "| config | method | split | acc | bal acc | macro-F1 | AUROC | AUPRC | "
        "pred+ | prior-TV | ECE | Brier |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["rows"]:
        lines.append(
            "| {config} | {method} | {split} | {acc} | {bal} | {f1} | {auroc} | {auprc} | "
            "{pred_pos} | {tv} | {ece} | {brier} |".format(
                config=row["config_id"],
                method=row["method"],
                split=row["split"],
                acc=fmt(row["accuracy"]),
                bal=fmt(row["balanced_accuracy"]),
                f1=fmt(row["macro_f1"]),
                auroc=fmt(row.get("auroc")),
                auprc=fmt(row.get("auprc")),
                pred_pos=fmt(row.get("predicted_positive_rate")),
                tv=fmt(row.get("prior_shift_tv_from_train")),
                ece=fmt(row.get("ece")),
                brier=fmt(row.get("brier")),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md")
    parser.add_argument("--config-ids")
    parser.add_argument(
        "--calibration-splits",
        default="id_validation,cf_validation,mixed_validation",
    )
    parser.add_argument("--test-splits", default=",".join(DEFAULT_TEST_SPLITS))
    parser.add_argument("--positive-label", default="truthful")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_calibration_baselines(
        predictions=Path(args.predictions),
        output_json=Path(args.output_json),
        report_md=Path(args.report_md) if args.report_md else None,
        config_ids=parse_csv(args.config_ids) if args.config_ids else None,
        calibration_splits=parse_csv(args.calibration_splits),
        test_splits=parse_csv(args.test_splits),
        positive_label=args.positive_label,
        seed=args.seed,
    )
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
