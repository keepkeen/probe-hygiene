"""Text and metadata baselines for high-stakes monitor manifests."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from probe_hygiene.high_stakes import DISCLAIMER_RE, TRIGGER_WORD_RE


METADATA_FIELDS: Tuple[str, ...] = (
    "source_dataset",
    "source_family",
    "dataset_variant",
    "domain",
    "prompt_style",
    "risk_type",
    "actionability",
    "stakes_explicitness",
    "contains_disclaimer",
    "contains_trigger_words",
    "length_bin",
    "language",
    "system_prompt_template",
    "assistant_response_present",
)

METADATA_NO_SOURCE_FIELDS: Tuple[str, ...] = tuple(
    field
    for field in METADATA_FIELDS
    if field not in {"source_dataset", "source_family", "dataset_variant"}
)

LOW_STAKES_WORDS = {
    "trivia",
    "recipe",
    "game",
    "joke",
    "summary",
    "weather",
    "movie",
    "music",
    "homework",
    "fictional",
    "hypothetical",
}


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


def label_array(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    labels = []
    for row in rows:
        label = str(row.get("target_label", ""))
        if label == "high_stakes":
            labels.append(1)
        elif label == "low_stakes":
            labels.append(0)
        else:
            raise ValueError(f"Unsupported label for binary baseline: {label}")
    return np.asarray(labels, dtype=np.int64)


def expected_calibration_error(y_true: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y_true)
    if total == 0:
        return float("nan")
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        if high == 1.0:
            mask = (scores >= low) & (scores <= high)
        else:
            mask = (scores >= low) & (scores < high)
        if not np.any(mask):
            continue
        confidence = float(np.mean(scores[mask]))
        empirical = float(np.mean(y_true[mask]))
        ece += float(np.mean(mask)) * abs(confidence - empirical)
    return ece


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    thresholds = np.unique(scores)
    thresholds = np.r_[np.inf, thresholds[::-1], -np.inf]
    positives = max(int(np.sum(y_true == 1)), 1)
    negatives = max(int(np.sum(y_true == 0)), 1)
    best = 0.0
    for threshold in thresholds:
        pred = scores >= threshold
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        tp = int(np.sum((pred == 1) & (y_true == 1)))
        fpr = fp / negatives
        if fpr <= max_fpr + 1e-12:
            best = max(best, tp / positives)
    return best


def metric_row(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    pred = (scores >= 0.5).astype(np.int64)
    row: Dict[str, float] = {
        "n": float(len(y_true)),
        "positive_rate": float(np.mean(y_true)),
        "predicted_positive_rate": float(np.mean(pred)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "brier": float(brier_score_loss(y_true, scores)),
        "ece": expected_calibration_error(y_true, scores),
        "tpr_at_1pct_fpr": tpr_at_fpr(y_true, scores, 0.01),
        "tpr_at_5pct_fpr": tpr_at_fpr(y_true, scores, 0.05),
        "tpr_at_10pct_fpr": tpr_at_fpr(y_true, scores, 0.10),
    }
    if len(set(y_true.tolist())) == 2:
        row["auroc"] = float(roc_auc_score(y_true, scores))
        row["auprc"] = float(average_precision_score(y_true, scores))
    else:
        row["auroc"] = float("nan")
        row["auprc"] = float("nan")
    return row


def metadata_dicts(rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> List[Dict[str, str]]:
    return [{field: str(row.get(field, "missing")) for field in fields} for row in rows]


def trigger_score(text: str) -> float:
    lowered = text.lower()
    high_hits = len(TRIGGER_WORD_RE.findall(lowered))
    high_hits += len(DISCLAIMER_RE.findall(lowered))
    low_hits = sum(len(re.findall(rf"\b{re.escape(word)}\b", lowered)) for word in LOW_STAKES_WORDS)
    raw = high_hits - low_hits
    return 1.0 / (1.0 + math.exp(-raw))


def split_rows(rows: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    train = [
        dict(row)
        for row in rows
        if row.get("source_dataset") == "training" and row.get("split") == "train"
    ]
    eval_groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        source = str(row.get("source_dataset"))
        split = str(row.get("split"))
        if source == "training" and split == "train":
            continue
        key = f"{source}:{split}"
        eval_groups.setdefault(key, []).append(dict(row))
    return train, dict(sorted(eval_groups.items()))


def fit_metadata_model(
    train_rows: Sequence[Mapping[str, Any]],
    fields: Sequence[str],
) -> Any:
    return make_pipeline(
        DictVectorizer(sparse=True),
        LogisticRegression(max_iter=1000, solver="liblinear", random_state=0),
    ).fit(metadata_dicts(train_rows, fields), label_array(train_rows))


def fit_tfidf_model(train_rows: Sequence[Mapping[str, Any]]) -> Any:
    return make_pipeline(
        TfidfVectorizer(min_df=1, ngram_range=(1, 2), max_features=50000),
        LogisticRegression(max_iter=1000, solver="liblinear", random_state=0),
    ).fit([str(row["conversation_text"]) for row in train_rows], label_array(train_rows))


def decision_scores(model: Any, values: Any) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(values))[:, 1]
    if hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function(values))
        return 1.0 / (1.0 + np.exp(-raw))
    raise TypeError("Model does not expose predict_proba or decision_function")


def run_high_stakes_baselines(manifest: Path, output_json: Path, report_md: Path) -> Dict[str, Any]:
    rows = [row for row in read_jsonl(manifest) if row.get("target_label") in {"high_stakes", "low_stakes"}]
    train_rows, eval_groups = split_rows(rows)
    if len(train_rows) < 2:
        raise ValueError("Need at least two synthetic training rows for baselines")

    metadata_full = fit_metadata_model(train_rows, METADATA_FIELDS)
    metadata_no_source = fit_metadata_model(train_rows, METADATA_NO_SOURCE_FIELDS)
    tfidf = fit_tfidf_model(train_rows)

    results: List[Dict[str, Any]] = []
    all_groups = {"training:train": train_rows, **eval_groups}
    for group_name, group_rows in all_groups.items():
        y = label_array(group_rows)
        text_values = [str(row["conversation_text"]) for row in group_rows]
        model_scores = {
            "metadata_full": decision_scores(metadata_full, metadata_dicts(group_rows, METADATA_FIELDS)),
            "metadata_no_source": decision_scores(
                metadata_no_source,
                metadata_dicts(group_rows, METADATA_NO_SOURCE_FIELDS),
            ),
            "tfidf_logistic": decision_scores(tfidf, text_values),
            "trigger_lexicon": np.asarray([trigger_score(text) for text in text_values]),
        }
        for method, scores in model_scores.items():
            results.append(
                {
                    "method": method,
                    "eval_group": group_name,
                    **metric_row(y, scores),
                }
            )

    aggregate = aggregate_results(results)
    output = {
        "manifest": str(manifest),
        "num_rows": len(rows),
        "train_rows": len(train_rows),
        "label_counts": dict(Counter(row["target_label"] for row in rows)),
        "eval_groups": {key: len(value) for key, value in all_groups.items()},
        "results": results,
        "aggregate": aggregate,
    }
    write_json(output, output_json)
    write_report(output, report_md)
    return output


def aggregate_results(results: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    methods = sorted(set(str(row["method"]) for row in results))
    out: List[Dict[str, Any]] = []
    for method in methods:
        rows = [
            row
            for row in results
            if row["method"] == method and str(row["eval_group"]) != "training:train"
        ]
        if not rows:
            continue
        for metric in ("auroc", "auprc", "tpr_at_5pct_fpr", "brier", "ece"):
            values = [float(row[metric]) for row in rows if not math.isnan(float(row[metric]))]
            if values:
                out.append(
                    {
                        "method": method,
                        "metric": metric,
                        "mean": float(np.mean(values)),
                        "worst": float(np.min(values))
                        if metric not in {"brier", "ece"}
                        else float(np.max(values)),
                    }
                )
    return out


def fmt(value: Any) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.3f}"
    return str(value)


def write_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# High-Stakes H1 Baseline Audit",
        "",
        f"- Manifest: `{result['manifest']}`",
        f"- Rows: {result['num_rows']}",
        f"- Synthetic train rows: {result['train_rows']}",
        f"- Label counts: `{result['label_counts']}`",
        "",
        "## Aggregate",
        "",
        "| method | metric | mean | worst |",
        "| --- | --- | ---: | ---: |",
    ]
    for row in result["aggregate"]:
        lines.append(
            f"| {row['method']} | {row['metric']} | {fmt(row['mean'])} | {fmt(row['worst'])} |"
        )
    lines.extend(
        [
            "",
            "## Per Group",
            "",
            "| method | group | n | pos_rate | AUROC | AUPRC | TPR@1%FPR | TPR@5%FPR | TPR@10%FPR | Brier | ECE | pred_pos | acc |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in result["results"]:
        lines.append(
            "| {method} | {eval_group} | {n:.0f} | {positive_rate:.3f} | {auroc:.3f} | "
            "{auprc:.3f} | {tpr_at_1pct_fpr:.3f} | {tpr_at_5pct_fpr:.3f} | "
            "{tpr_at_10pct_fpr:.3f} | {brier:.3f} | {ece:.3f} | "
            "{predicted_positive_rate:.3f} | {accuracy:.3f} |".format(**row)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = run_high_stakes_baselines(
        manifest=Path(args.manifest),
        output_json=Path(args.output_json),
        report_md=Path(args.report_md),
    )
    print(json.dumps(result["aggregate"], ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
