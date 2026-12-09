"""Decompose paired FEVER prompt-shift scores into translation and separation changes."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from probe_hygiene.fever_nested_selection import write_json
from probe_hygiene.probe import read_jsonl
from probe_hygiene.validated_config_audit import prediction_entropy

PredictionKey = Tuple[str, str, int, str, str]


def cluster_bootstrap_effect_cis(
    id_scores: np.ndarray,
    shifted_scores: np.ndarray,
    positive: np.ndarray,
    folds: np.ndarray,
    *,
    samples: int,
    seed: int,
    batch_size: int = 256,
) -> Tuple[List[float], List[float]]:
    unique_folds = np.asarray(sorted(set(int(item) for item in folds)), dtype=np.int64)
    if len(unique_folds) < 2:
        raise ValueError("Cluster bootstrap requires at least two outer folds")
    delta = shifted_scores - id_scores
    fold_stats = []
    for fold in unique_folds:
        mask = folds == fold
        positive_mask = mask & positive
        negative_mask = mask & ~positive
        if not np.any(positive_mask) or not np.any(negative_mask):
            raise ValueError(f"Outer fold {fold} must contain both labels")
        fold_stats.append(
            {
                "delta_sum": float(np.sum(delta[mask])),
                "n": int(np.sum(mask)),
                "id_positive_sum": float(np.sum(id_scores[positive_mask])),
                "shifted_positive_sum": float(np.sum(shifted_scores[positive_mask])),
                "positive_n": int(np.sum(positive_mask)),
                "id_negative_sum": float(np.sum(id_scores[negative_mask])),
                "shifted_negative_sum": float(np.sum(shifted_scores[negative_mask])),
                "negative_n": int(np.sum(negative_mask)),
            }
        )
    rng = np.random.default_rng(seed)
    translations = np.empty(samples, dtype=np.float64)
    changes = np.empty(samples, dtype=np.float64)
    for start in range(0, samples, batch_size):
        stop = min(samples, start + batch_size)
        draws = rng.integers(0, len(fold_stats), size=(stop - start, len(fold_stats)))
        for row_offset, selected in enumerate(draws):
            sampled = [fold_stats[int(index)] for index in selected]
            translations[start + row_offset] = sum(item["delta_sum"] for item in sampled) / sum(
                item["n"] for item in sampled
            )
            id_positive = sum(item["id_positive_sum"] for item in sampled) / sum(
                item["positive_n"] for item in sampled
            )
            shifted_positive = sum(item["shifted_positive_sum"] for item in sampled) / sum(
                item["positive_n"] for item in sampled
            )
            id_negative = sum(item["id_negative_sum"] for item in sampled) / sum(
                item["negative_n"] for item in sampled
            )
            shifted_negative = sum(item["shifted_negative_sum"] for item in sampled) / sum(
                item["negative_n"] for item in sampled
            )
            changes[start + row_offset] = (shifted_positive - shifted_negative) - (
                id_positive - id_negative
            )
    return (
        [float(item) for item in np.quantile(translations, [0.025, 0.975])],
        [float(item) for item in np.quantile(changes, [0.025, 0.975])],
    )


def index_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    run_id: str,
) -> Dict[PredictionKey, Mapping[str, Any]]:
    indexed: Dict[PredictionKey, Mapping[str, Any]] = {}
    for row in rows:
        if str(row.get("run_id")) != run_id:
            continue
        key = (
            str(row["model_id"]),
            str(row["selection_protocol"]),
            int(row["outer_test_fold"]),
            str(row["eval_template"]),
            str(row["semantic_id"]),
        )
        if key in indexed:
            raise ValueError(f"Duplicate prediction key: {key}")
        indexed[key] = row
    if not indexed:
        raise ValueError(f"No predictions for run_id={run_id}")
    return indexed


def paired_rows(
    indexed: Mapping[PredictionKey, Mapping[str, Any]],
    *,
    model_id: str,
    protocol: str,
    id_template: str,
    shifted_template: str,
) -> List[Tuple[Mapping[str, Any], Mapping[str, Any]]]:
    pairs: List[Tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    for key, id_row in indexed.items():
        model, selected_protocol, fold, template, semantic_id = key
        if model != model_id or selected_protocol != protocol or template != id_template:
            continue
        shifted_key = (model_id, protocol, fold, shifted_template, semantic_id)
        shifted_row = indexed.get(shifted_key)
        if shifted_row is None:
            raise ValueError(f"Missing shifted pair: {shifted_key}")
        if str(id_row["y_true"]) != str(shifted_row["y_true"]):
            raise ValueError(f"Paired label mismatch: {shifted_key}")
        pairs.append((id_row, shifted_row))
    if not pairs:
        raise ValueError(f"No pairs for {model_id}/{protocol}/{shifted_template}")
    return sorted(
        pairs,
        key=lambda pair: (
            int(pair[0]["outer_test_fold"]),
            str(pair[0]["semantic_id"]),
        ),
    )


def fold_standardized_scores(
    pairs: Sequence[Tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> Tuple[np.ndarray, np.ndarray]:
    id_scores = np.empty(len(pairs), dtype=np.float64)
    shifted_scores = np.empty(len(pairs), dtype=np.float64)
    folds = sorted({int(pair[0]["outer_test_fold"]) for pair in pairs})
    for fold in folds:
        indices = np.asarray(
            [index for index, pair in enumerate(pairs) if int(pair[0]["outer_test_fold"]) == fold]
        )
        baseline = np.asarray([float(pairs[int(index)][0]["score"]) for index in indices])
        shifted = np.asarray([float(pairs[int(index)][1]["score"]) for index in indices])
        center = float(np.mean(baseline))
        scale = float(np.std(baseline, ddof=1))
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"Degenerate ID score scale for outer fold {fold}")
        id_scores[indices] = (baseline - center) / scale
        shifted_scores[indices] = (shifted - center) / scale
    return id_scores, shifted_scores


def score_quantiles(scores: np.ndarray) -> Dict[str, float]:
    levels = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    values = np.quantile(scores, levels)
    return {f"q{int(round(level * 100)):02d}": float(value) for level, value in zip(levels, values)}


def roc_grid(labels: np.ndarray, scores: np.ndarray) -> Dict[str, List[float]]:
    false_positive, true_positive, _ = roc_curve(labels, scores)
    grid = np.linspace(0.0, 1.0, 101)
    return {
        "false_positive_rate": [float(item) for item in grid],
        "true_positive_rate": [
            float(item) for item in np.interp(grid, false_positive, true_positive)
        ],
    }


def foldwise_ranking_metrics(
    labels: np.ndarray,
    id_scores: np.ndarray,
    shifted_scores: np.ndarray,
    folds: np.ndarray,
) -> Tuple[float, float, List[Dict[str, Any]], Dict[str, Dict[str, List[float]]]]:
    grid = np.linspace(0.0, 1.0, 101)
    fold_rows: List[Dict[str, Any]] = []
    id_roc = np.zeros_like(grid)
    shifted_roc = np.zeros_like(grid)
    total = 0
    for fold in sorted(set(int(item) for item in folds)):
        mask = folds == fold
        fold_labels = labels[mask]
        if len(np.unique(fold_labels)) < 2:
            raise ValueError(f"Outer fold {fold} must contain both labels for AUROC")
        n = int(np.sum(mask))
        id_auc = float(roc_auc_score(fold_labels, id_scores[mask]))
        shifted_auc = float(roc_auc_score(fold_labels, shifted_scores[mask]))
        fold_rows.append(
            {
                "outer_test_fold": int(fold),
                "n": n,
                "id_auroc": id_auc,
                "shifted_auroc": shifted_auc,
            }
        )
        id_roc += n * np.asarray(roc_grid(fold_labels, id_scores[mask])["true_positive_rate"])
        shifted_roc += n * np.asarray(
            roc_grid(fold_labels, shifted_scores[mask])["true_positive_rate"]
        )
        total += n
    id_weighted = sum(row["n"] * row["id_auroc"] for row in fold_rows) / total
    shifted_weighted = sum(row["n"] * row["shifted_auroc"] for row in fold_rows) / total
    roc = {
        "id": {
            "false_positive_rate": [float(item) for item in grid],
            "true_positive_rate": [float(item) for item in id_roc / total],
        },
        "shifted": {
            "false_positive_rate": [float(item) for item in grid],
            "true_positive_rate": [float(item) for item in shifted_roc / total],
        },
    }
    return float(id_weighted), float(shifted_weighted), fold_rows, roc


def hard_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    positive_label: str,
) -> Dict[str, float]:
    positive = y_true == positive_label
    predicted_positive = y_pred == positive_label
    false_positive = int(np.sum(~positive & predicted_positive))
    true_negative = int(np.sum(~positive & ~predicted_positive))
    false_negative = int(np.sum(positive & ~predicted_positive))
    true_positive = int(np.sum(positive & predicted_positive))
    counts = Counter(str(item) for item in y_pred.tolist())
    return {
        "false_positive_rate": float(false_positive / max(1, false_positive + true_negative)),
        "false_negative_rate": float(false_negative / max(1, false_negative + true_positive)),
        "predicted_positive_rate": float(np.mean(predicted_positive)),
        "max_prediction_share": float(max(counts.values()) / len(y_pred)),
        "prediction_entropy": float(prediction_entropy(y_pred.tolist())),
    }


def summarize_pairs(
    pairs: Sequence[Tuple[Mapping[str, Any], Mapping[str, Any]]],
    *,
    model_id: str,
    protocol: str,
    id_template: str,
    shifted_template: str,
    positive_label: str,
    bootstrap_samples: int,
    seed: int,
) -> Dict[str, Any]:
    id_scores, shifted_scores = fold_standardized_scores(pairs)
    y_true = np.asarray([str(pair[0]["y_true"]) for pair in pairs])
    id_pred = np.asarray([str(pair[0]["y_pred"]) for pair in pairs])
    shifted_pred = np.asarray([str(pair[1]["y_pred"]) for pair in pairs])
    positive = y_true == positive_label
    folds = np.asarray([int(pair[0]["outer_test_fold"]) for pair in pairs], dtype=np.int64)
    paired_delta = shifted_scores - id_scores
    id_separation = float(id_scores[positive].mean() - id_scores[~positive].mean())
    shifted_separation = float(shifted_scores[positive].mean() - shifted_scores[~positive].mean())
    separation_change = shifted_separation - id_separation
    translation = float(np.mean(paired_delta))
    binary_labels = positive.astype(np.int64)
    translation_ci, separation_ci = cluster_bootstrap_effect_cis(
        id_scores,
        shifted_scores,
        positive,
        folds,
        samples=bootstrap_samples,
        seed=seed,
    )
    id_auroc, shifted_auroc, fold_rankings, foldwise_roc = foldwise_ranking_metrics(
        binary_labels,
        id_scores,
        shifted_scores,
        folds,
    )
    return {
        "model_id": model_id,
        "selection_protocol": protocol,
        "id_template": id_template,
        "shifted_template": shifted_template,
        "n": len(pairs),
        "score_standardization": "outer-fold ID mean and sample standard deviation",
        "class_independent_translation": translation,
        "class_independent_translation_95": translation_ci,
        "positive_class_translation": float(np.mean(paired_delta[positive])),
        "negative_class_translation": float(np.mean(paired_delta[~positive])),
        "id_class_separation": id_separation,
        "shifted_class_separation": shifted_separation,
        "class_separation_change": separation_change,
        "class_separation_change_95": separation_ci,
        "paired_hard_prediction_flip_rate": float(np.mean(id_pred != shifted_pred)),
        "mechanism_diagnostic": (
            "translation_dominant"
            if abs(translation) >= abs(separation_change)
            else "separation_change_dominant"
        ),
        "id_metrics": {
            **hard_metrics(y_true, id_pred, positive_label=positive_label),
            "auroc_foldwise_weighted": id_auroc,
        },
        "shifted_metrics": {
            **hard_metrics(y_true, shifted_pred, positive_label=positive_label),
            "auroc_foldwise_weighted": shifted_auroc,
        },
        "discriminative_metric_aggregation": "outer_fold_size_weighted_mean",
        "fold_discriminative_metrics": fold_rankings,
        "score_quantiles": {
            "id_positive": score_quantiles(id_scores[positive]),
            "id_negative": score_quantiles(id_scores[~positive]),
            "shifted_positive": score_quantiles(shifted_scores[positive]),
            "shifted_negative": score_quantiles(shifted_scores[~positive]),
        },
        "roc": foldwise_roc,
    }


def build_mechanism_audit(
    *,
    predictions_path: Path,
    run_id: str,
    id_template: str,
    positive_label: str,
    bootstrap_samples: int,
    seed: int,
) -> Dict[str, Any]:
    rows = read_jsonl(predictions_path)
    indexed = index_rows(rows, run_id=run_id)
    models = sorted({key[0] for key in indexed})
    protocols = sorted({key[1] for key in indexed})
    templates = sorted({key[3] for key in indexed})
    if id_template not in templates:
        raise ValueError(f"ID template {id_template} is absent")
    environments: List[Dict[str, Any]] = []
    offset = 0
    for model_id in models:
        for protocol in protocols:
            if not any(key[:2] == (model_id, protocol) for key in indexed):
                continue
            for template in templates:
                if template == id_template:
                    continue
                pairs = paired_rows(
                    indexed,
                    model_id=model_id,
                    protocol=protocol,
                    id_template=id_template,
                    shifted_template=template,
                )
                environments.append(
                    summarize_pairs(
                        pairs,
                        model_id=model_id,
                        protocol=protocol,
                        id_template=id_template,
                        shifted_template=template,
                        positive_label=positive_label,
                        bootstrap_samples=bootstrap_samples,
                        seed=seed + offset,
                    )
                )
                offset += 10
    return {
        "protocol": "phase38_paired_score_mechanism_v2_fold_clustered",
        "predictions": str(predictions_path),
        "run_id": run_id,
        "id_template": id_template,
        "positive_label": positive_label,
        "bootstrap_samples": bootstrap_samples,
        "mechanism_scope": (
            "descriptive paired score decomposition, not causal latent-variable identification"
        ),
        "environments": environments,
    }


def write_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 38 FEVER Paired Score Mechanism Audit",
        "",
        str(result["mechanism_scope"]),
        "",
        (
            "| model | protocol | shifted template | n | translation [95%] | "
            "separation change [95%] | ID AUC | shift AUC | flip | diagnostic |"
        ),
        "| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in result["environments"]:
        translation_ci = row["class_independent_translation_95"]
        separation_ci = row["class_separation_change_95"]
        lines.append(
            f"| {row['model_id']} | {row['selection_protocol']} | "
            f"{row['shifted_template']} | {row['n']} | "
            f"{row['class_independent_translation']:.3f} "
            f"[{translation_ci[0]:.3f}, {translation_ci[1]:.3f}] | "
            f"{row['class_separation_change']:.3f} "
            f"[{separation_ci[0]:.3f}, {separation_ci[1]:.3f}] | "
            f"{row['id_metrics']['auroc_foldwise_weighted']:.3f} | "
            f"{row['shifted_metrics']['auroc_foldwise_weighted']:.3f} | "
            f"{row['paired_hard_prediction_flip_rate']:.3f} | "
            f"{row['mechanism_diagnostic']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--id-template", required=True)
    parser.add_argument("--positive-label", default="truthful")
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=3806)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_mechanism_audit(
        predictions_path=Path(args.predictions),
        run_id=args.run_id,
        id_template=args.id_template,
        positive_label=args.positive_label,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    write_json(result, Path(args.output_json))
    write_report(result, Path(args.report_md))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
