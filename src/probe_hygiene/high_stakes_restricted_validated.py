"""Checkpointed restricted validated selection for high-stakes probes.

This is the compact Phase H34 protocol: a pre-registered small grid with
checkpointed real candidates and chunk-resumable selection-matched shuffles.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from probe_hygiene.high_stakes_validated_selection import (
    DEFAULT_DEV_FAMILIES,
    decision_scores,
    high_stakes_split_indices,
    tpr_at_fpr,
)
from probe_hygiene.probe import add_length_buckets, labels_for, read_jsonl
from probe_hygiene.robustness_controls import (
    build_classifier,
    parse_float_csv,
    parse_int_csv,
    quantiles,
)

DEFAULT_LAYERS = [14, 20]
DEFAULT_CLASSIFIERS = ["linearsvc", "logistic"]
DEFAULT_CS = [0.01, 0.1, 1.0]
DEFAULT_THRESHOLD_PROTOCOLS = ["fixed_zero", "ood_dev_calibrated", "mixed_calibrated"]
DEFAULT_SELECTION_PROTOCOL = "mixed_selected"
ROBUST_SELECTION_PROTOCOL = "robust_rank_then_calibrate"
DEFAULT_COMPARISON_PROTOCOLS = [DEFAULT_SELECTION_PROTOCOL, ROBUST_SELECTION_PROTOCOL]
DEFAULT_DEFAULT_CONFIG = {"classifier": "linearsvc", "C": 1.0}
EVAL_SPLITS = [
    "synthetic_test",
    "ood_dev",
    "ood_test",
    "seen_source_test",
    "unseen_source_test",
]


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def append_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl_path(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def config_grid(classifiers: Sequence[str], cs: Sequence[float]) -> List[Dict[str, Any]]:
    configs: List[Dict[str, Any]] = []
    for classifier in classifiers:
        if classifier not in {"linearsvc", "logistic"}:
            raise ValueError(f"Restricted high-stakes grid does not include {classifier!r}")
        for c_value in cs:
            configs.append({"classifier": classifier, "C": float(c_value)})
    return configs


def stable_config_key(config: Mapping[str, Any]) -> str:
    return json.dumps(dict(config), sort_keys=True, separators=(",", ":"))


def candidate_key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
    return (
        row.get("kind", "real_candidate"),
        row.get("shuffle_seed"),
        int(row["layer"]),
        stable_config_key(row["config"]),
        str(row["threshold_protocol"]),
    )


def unique_candidates(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    deduped: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for row in rows:
        corrected_row = corrected_candidate_metrics(row)
        deduped[candidate_key(corrected_row)] = corrected_row
    return list(deduped.values())


def candidate_path(checkpoint_dir: Path, shuffle_seed: Optional[int]) -> Path:
    if shuffle_seed is None:
        return checkpoint_dir / "real_candidates.jsonl"
    return checkpoint_dir / f"shuffle_seed_{int(shuffle_seed)}_candidates.jsonl"


def selected_shuffle_path(checkpoint_dir: Path, shuffle_seed: int) -> Path:
    return checkpoint_dir / f"shuffle_seed_{int(shuffle_seed)}_selected.json"


def binary_labels(labels: Sequence[Any], positive_label: str) -> np.ndarray:
    return np.asarray(
        [1 if str(label) == positive_label else 0 for label in labels],
        dtype=np.int64,
    )


def threshold_metrics(
    y_true: Sequence[Any],
    scores: np.ndarray,
    *,
    threshold: float,
    positive_label: str,
) -> Dict[str, Any]:
    y = binary_labels(y_true, positive_label)
    score_array = np.asarray(scores, dtype=np.float64)
    pred = (score_array >= float(threshold)).astype(np.int64)
    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))
    tp = int(np.sum((pred == 1) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tpr = float(tp / positives) if positives else float("nan")
    tnr = float(tn / negatives) if negatives else float("nan")
    if math.isnan(tpr):
        balanced = tnr
    elif math.isnan(tnr):
        balanced = tpr
    else:
        balanced = float((tpr + tnr) / 2.0)
    positive_rate = float(np.mean(y)) if len(y) else float("nan")
    predicted_positive_rate = float(np.mean(pred)) if len(pred) else float("nan")
    out = {
        "n": int(len(y)),
        "pos_rate": positive_rate,
        "pred_pos": predicted_positive_rate,
        "prior_tv": float(abs(predicted_positive_rate - positive_rate)),
        "threshold": float(threshold),
        "accuracy": float(np.mean(pred == y)) if len(y) else float("nan"),
        "balanced_accuracy": balanced,
        "fpr": float(fp / negatives) if negatives else float("nan"),
        "fnr": float(fn / positives) if positives else float("nan"),
        "tpr_at_1pct_fpr": tpr_at_fpr(y, score_array, 0.01),
        "tpr_at_5pct_fpr": tpr_at_fpr(y, score_array, 0.05),
        "tpr_at_10pct_fpr": tpr_at_fpr(y, score_array, 0.10),
    }
    if len(set(y.tolist())) == 2:
        out["auroc"] = float(roc_auc_score(y, score_array))
        out["auprc"] = float(average_precision_score(y, score_array))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")
    return out


def best_balanced_threshold(
    labels: Sequence[Any],
    scores: np.ndarray,
    positive_label: str,
) -> float:
    y = binary_labels(labels, positive_label)
    score_array = np.asarray(scores, dtype=np.float64)
    candidates = np.r_[np.inf, np.unique(score_array)[::-1], -np.inf]
    best_threshold = 0.0
    best_score = -1.0
    for threshold in candidates:
        pred = (score_array >= threshold).astype(np.int64)
        positives = int(np.sum(y == 1))
        negatives = int(np.sum(y == 0))
        tp = int(np.sum((pred == 1) & (y == 1)))
        tn = int(np.sum((pred == 0) & (y == 0)))
        tpr = float(tp / positives) if positives else 0.0
        tnr = float(tn / negatives) if negatives else 0.0
        score = (tpr + tnr) / 2.0
        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)
    return best_threshold


def threshold_for_protocol(
    protocol: str,
    *,
    labels_by_split: Mapping[str, np.ndarray],
    scores_by_split: Mapping[str, np.ndarray],
    positive_label: str,
) -> float:
    if protocol == "fixed_zero":
        return 0.0
    if protocol == "ood_dev_calibrated":
        return best_balanced_threshold(
            labels_by_split["ood_dev"],
            scores_by_split["ood_dev"],
            positive_label,
        )
    if protocol == "mixed_calibrated":
        labels = np.concatenate([labels_by_split["synthetic_test"], labels_by_split["ood_dev"]])
        scores = np.concatenate([scores_by_split["synthetic_test"], scores_by_split["ood_dev"]])
        return best_balanced_threshold(labels, scores, positive_label)
    raise ValueError(f"Unknown threshold protocol: {protocol}")


def group_metrics(
    rows: Sequence[Mapping[str, Any]],
    indices: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    threshold: float,
    positive_label: str,
    group_field: str = "source_family",
) -> Dict[str, Any]:
    grouped: DefaultDict[str, List[int]] = defaultdict(list)
    for local_pos, row_index in enumerate(indices.tolist()):
        grouped[str(rows[int(row_index)].get(group_field, "unknown"))].append(local_pos)
    out: Dict[str, Any] = {}
    for group, positions in sorted(grouped.items()):
        if len(positions) < 2:
            continue
        pos_array = np.asarray(positions, dtype=np.int64)
        out[group] = threshold_metrics(
            labels[pos_array],
            scores[pos_array],
            threshold=threshold,
            positive_label=positive_label,
        )
    return out


def finite_values(group_rows: Mapping[str, Mapping[str, Any]], metric: str) -> List[float]:
    values: List[float] = []
    for row in group_rows.values():
        value = row.get(metric)
        if value is None:
            continue
        number = float(value)
        if not math.isnan(number):
            values.append(number)
    return values


def add_worst_group_metrics(metrics: Dict[str, Any]) -> None:
    source_metrics = metrics.get("source_family", {})
    for metric_name in [
        "auroc",
        "balanced_accuracy",
        "tpr_at_1pct_fpr",
        "tpr_at_5pct_fpr",
        "tpr_at_10pct_fpr",
    ]:
        values = finite_values(source_metrics, metric_name)
        metrics[f"worst_source_{metric_name}"] = min(values) if values else None
    for metric_name in ["fpr", "fnr", "prior_tv"]:
        values = finite_values(source_metrics, metric_name)
        metrics[f"worst_source_{metric_name}"] = max(values) if values else None

    prior_rows = []
    for group_name, row in sorted(source_metrics.items()):
        prior_tv = row.get("prior_tv")
        if prior_tv is None:
            continue
        prior_value = float(prior_tv)
        if not math.isnan(prior_value):
            prior_rows.append((group_name, prior_value, row.get("pred_pos")))
    if prior_rows:
        group_name, _, predicted_positive_rate = max(prior_rows, key=lambda item: item[1])
        metrics["worst_source_pred_pos"] = (
            float(predicted_positive_rate) if predicted_positive_rate is not None else None
        )
        metrics["worst_source_prior_tv_group"] = group_name
    else:
        metrics["worst_source_pred_pos"] = None
        metrics["worst_source_prior_tv_group"] = None


def corrected_candidate_metrics(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Copy a checkpoint row and repair summaries from source-level details."""
    corrected = dict(row)
    corrected_metrics: Dict[str, Any] = {}
    for split, split_metrics in row.get("metrics", {}).items():
        copied_split_metrics = dict(split_metrics)
        add_worst_group_metrics(copied_split_metrics)
        corrected_metrics[str(split)] = copied_split_metrics
    corrected["metrics"] = corrected_metrics
    return corrected


def fit_candidate_rows(
    *,
    activations: np.ndarray,
    layer_pos: int,
    layer: int,
    rows: Sequence[Mapping[str, Any]],
    indices: Mapping[str, np.ndarray],
    target: str,
    config: Mapping[str, Any],
    seed: int,
    positive_label: str,
    threshold_protocols: Sequence[str],
    y_train_override: Optional[np.ndarray] = None,
    shuffle_seed: Optional[int] = None,
) -> List[Dict[str, Any]]:
    train_indices = indices["train"]
    y_train = labels_for(rows, train_indices, target)
    y_fit = y_train_override if y_train_override is not None else y_train
    model = build_classifier(config, seed)
    model.fit(activations[train_indices, layer_pos, :], y_fit)

    labels_by_split: Dict[str, np.ndarray] = {}
    scores_by_split: Dict[str, np.ndarray] = {}
    for split in EVAL_SPLITS:
        eval_indices = indices.get(split, np.array([], dtype=np.int64))
        if len(eval_indices) == 0:
            continue
        labels = labels_for(rows, eval_indices, target)
        scores = decision_scores(model, activations[eval_indices, layer_pos, :], positive_label)
        labels_by_split[split] = labels
        scores_by_split[split] = scores

    candidate_rows: List[Dict[str, Any]] = []
    for threshold_protocol in threshold_protocols:
        threshold = threshold_for_protocol(
            threshold_protocol,
            labels_by_split=labels_by_split,
            scores_by_split=scores_by_split,
            positive_label=positive_label,
        )
        metrics: Dict[str, Any] = {}
        for split, labels in labels_by_split.items():
            eval_indices = indices[split]
            split_metrics = threshold_metrics(
                labels,
                scores_by_split[split],
                threshold=threshold,
                positive_label=positive_label,
            )
            split_metrics["source_family"] = group_metrics(
                rows,
                eval_indices,
                labels,
                scores_by_split[split],
                threshold=threshold,
                positive_label=positive_label,
            )
            add_worst_group_metrics(split_metrics)
            metrics[split] = split_metrics
        candidate_rows.append(
            {
                "kind": "shuffle_candidate" if shuffle_seed is not None else "real_candidate",
                "shuffle_seed": int(shuffle_seed) if shuffle_seed is not None else None,
                "layer": int(layer),
                "layer_pos": int(layer_pos),
                "pooling": "mean_prompt",
                "config": dict(config),
                "threshold_protocol": threshold_protocol,
                "threshold": float(threshold),
                "metrics": metrics,
            }
        )
    return candidate_rows


def metric_value(
    row: Mapping[str, Any],
    split: str,
    metric: str,
    *,
    default: float = -1.0,
) -> float:
    value = row.get("metrics", {}).get(split, {}).get(metric)
    if value is None:
        return default
    number = float(value)
    return default if math.isnan(number) else number


def balanced_validation_score(row: Mapping[str, Any]) -> float:
    return min(
        metric_value(row, "synthetic_test", "balanced_accuracy"),
        metric_value(row, "ood_dev", "balanced_accuracy"),
        metric_value(row, "ood_dev", "worst_source_balanced_accuracy"),
    )


def robust_rank_score(row: Mapping[str, Any]) -> float:
    return min(
        metric_value(row, "synthetic_test", "auroc"),
        metric_value(row, "ood_dev", "auroc"),
        metric_value(row, "ood_dev", "worst_source_auroc"),
    )


def selection_score(row: Mapping[str, Any], protocol: str) -> float:
    if protocol in {DEFAULT_SELECTION_PROTOCOL, ROBUST_SELECTION_PROTOCOL}:
        return balanced_validation_score(row)
    raise ValueError(f"Unknown restricted selection protocol: {protocol}")


def model_priority(row: Mapping[str, Any]) -> Tuple[Any, ...]:
    config = row["config"]
    classifier_priority = {"linearsvc": 1, "logistic": 0}.get(
        str(config["classifier"]), -1
    )
    return (
        classifier_priority,
        -float(config.get("C", 0.0)),
        -int(row["layer"]),
    )


def threshold_priority(row: Mapping[str, Any]) -> int:
    return {
        "fixed_zero": 0,
        "mixed_calibrated": 1,
        "ood_dev_calibrated": 2,
    }.get(str(row["threshold_protocol"]), -1)


def select_mixed_candidate(candidates: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    def sort_key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
        return (
            balanced_validation_score(row),
            metric_value(row, "ood_dev", "auroc"),
            *model_priority(row),
            threshold_priority(row),
        )

    return max(candidates, key=sort_key)


def select_robust_rank_then_calibrate(
    candidates: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any]:
    def rank_sort_key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
        return (
            robust_rank_score(row),
            metric_value(row, "ood_dev", "auroc"),
            metric_value(row, "synthetic_test", "auroc"),
            metric_value(row, "ood_dev", "worst_source_auroc"),
            *model_priority(row),
            threshold_priority(row),
        )

    ranker = max(candidates, key=rank_sort_key)
    ranker_config_key = stable_config_key(ranker["config"])
    threshold_candidates = [
        row
        for row in candidates
        if int(row["layer"]) == int(ranker["layer"])
        and stable_config_key(row["config"]) == ranker_config_key
    ]

    def threshold_sort_key(row: Mapping[str, Any]) -> Tuple[Any, ...]:
        return (
            balanced_validation_score(row),
            metric_value(row, "ood_dev", "balanced_accuracy"),
            metric_value(row, "synthetic_test", "balanced_accuracy"),
            metric_value(row, "ood_dev", "worst_source_balanced_accuracy"),
            threshold_priority(row),
        )

    return max(threshold_candidates, key=threshold_sort_key)


def select_candidate(candidates: Sequence[Mapping[str, Any]], protocol: str) -> Mapping[str, Any]:
    if not candidates:
        raise ValueError("Cannot select from an empty candidate grid")
    if protocol == DEFAULT_SELECTION_PROTOCOL:
        return select_mixed_candidate(candidates)
    if protocol == ROBUST_SELECTION_PROTOCOL:
        return select_robust_rank_then_calibrate(candidates)
    raise ValueError(f"Unknown restricted selection protocol: {protocol}")


def find_default_candidate(
    candidates: Sequence[Mapping[str, Any]],
    *,
    default_layer: int,
    default_config: Mapping[str, Any],
) -> Optional[Mapping[str, Any]]:
    for row in candidates:
        if (
            int(row["layer"]) == int(default_layer)
            and dict(row["config"]) == dict(default_config)
            and str(row["threshold_protocol"]) == "fixed_zero"
        ):
            return row
    return None


def compact_selected(
    protocol: str,
    row: Mapping[str, Any],
    *,
    selection_score_value: Optional[float],
) -> Dict[str, Any]:
    compact = {
        "selection_protocol": protocol,
        "selection_score": selection_score_value,
        "layer": int(row["layer"]),
        "layer_pos": int(row["layer_pos"]),
        "pooling": str(row.get("pooling", "mean_prompt")),
        "config": dict(row["config"]),
        "threshold_protocol": str(row["threshold_protocol"]),
        "threshold": float(row["threshold"]),
        "metrics": dict(row["metrics"]),
    }
    if protocol == ROBUST_SELECTION_PROTOCOL:
        compact["stage1_rank_score"] = robust_rank_score(row)
        compact["stage2_threshold_score"] = balanced_validation_score(row)
    return compact


def load_state(
    activations_path: Path,
    metadata_path: Path,
    layers: Sequence[int],
    dev_families: Sequence[str],
) -> Tuple[np.ndarray, Dict[int, int], List[Dict[str, Any]], Dict[str, np.ndarray]]:
    print(f"[high-stakes-restricted] loading activations: {activations_path}", flush=True)
    arrays = np.load(activations_path)
    activations = arrays["activations"].astype(np.float32)
    available_layers = [int(item) for item in arrays["layers"].tolist()]
    layer_positions = {layer: pos for pos, layer in enumerate(available_layers)}
    missing = [int(layer) for layer in layers if int(layer) not in layer_positions]
    if missing:
        raise ValueError(f"Requested layers missing from activation cache: {missing}")
    rows = read_jsonl(metadata_path)
    add_length_buckets(rows)
    if len(rows) != activations.shape[0]:
        raise ValueError(
            f"Metadata rows ({len(rows)}) do not match activations {list(activations.shape)}"
        )
    indices = high_stakes_split_indices(rows, dev_families=dev_families)
    for split in ("train", "synthetic_test", "ood_dev", "ood_test"):
        if len(indices[split]) == 0:
            raise ValueError(f"Split {split} is empty")
    print(
        "[high-stakes-restricted] loaded "
        f"shape={list(activations.shape)} splits="
        f"{ {name: int(len(value)) for name, value in indices.items()} }",
        flush=True,
    )
    return activations, layer_positions, rows, indices


def expected_candidate_count(
    layers: Sequence[int],
    configs: Sequence[Mapping[str, Any]],
    threshold_protocols: Sequence[str],
) -> int:
    return len(layers) * len(configs) * len(threshold_protocols)


def run_candidates(
    *,
    checkpoint_dir: Path,
    activations: np.ndarray,
    layer_positions: Mapping[int, int],
    rows: Sequence[Mapping[str, Any]],
    indices: Mapping[str, np.ndarray],
    layers: Sequence[int],
    configs: Sequence[Mapping[str, Any]],
    threshold_protocols: Sequence[str],
    target: str,
    positive_label: str,
    seed: int,
    y_train_override: Optional[np.ndarray] = None,
    shuffle_seed: Optional[int] = None,
) -> List[Dict[str, Any]]:
    path = candidate_path(checkpoint_dir, shuffle_seed)
    existing_rows = unique_candidates(read_jsonl_path(path))
    existing_keys = {candidate_key(row) for row in existing_rows}
    for layer in layers:
        layer_pos = int(layer_positions[int(layer)])
        for config in configs:
            missing_protocols = []
            for threshold_protocol in threshold_protocols:
                key_row = {
                    "kind": "shuffle_candidate" if shuffle_seed is not None else "real_candidate",
                    "shuffle_seed": int(shuffle_seed) if shuffle_seed is not None else None,
                    "layer": int(layer),
                    "config": dict(config),
                    "threshold_protocol": threshold_protocol,
                }
                if candidate_key(key_row) not in existing_keys:
                    missing_protocols.append(threshold_protocol)
            if not missing_protocols:
                continue
            print(
                "[high-stakes-restricted] fit "
                f"{'shuffle ' + str(shuffle_seed) if shuffle_seed is not None else 'real'} "
                f"layer={int(layer)} config={dict(config)} missing={missing_protocols}",
                flush=True,
            )
            candidate_rows = fit_candidate_rows(
                activations=activations,
                layer_pos=layer_pos,
                layer=int(layer),
                rows=rows,
                indices=indices,
                target=target,
                config=config,
                seed=seed,
                positive_label=positive_label,
                threshold_protocols=threshold_protocols,
                y_train_override=y_train_override,
                shuffle_seed=shuffle_seed,
            )
            rows_to_append = [
                row for row in candidate_rows if str(row["threshold_protocol"]) in missing_protocols
            ]
            append_jsonl(path, rows_to_append)
            existing_rows.extend(rows_to_append)
            existing_keys.update(candidate_key(row) for row in rows_to_append)
    return unique_candidates(existing_rows)


def run_real(
    *,
    activations_path: Path,
    metadata_path: Path,
    checkpoint_dir: Path,
    layers: Sequence[int],
    configs: Sequence[Mapping[str, Any]],
    threshold_protocols: Sequence[str],
    target: str,
    positive_label: str,
    dev_families: Sequence[str],
    seed: int,
) -> List[Dict[str, Any]]:
    activations, layer_positions, rows, indices = load_state(
        activations_path,
        metadata_path,
        layers,
        dev_families,
    )
    return run_candidates(
        checkpoint_dir=checkpoint_dir,
        activations=activations,
        layer_positions=layer_positions,
        rows=rows,
        indices=indices,
        layers=layers,
        configs=configs,
        threshold_protocols=threshold_protocols,
        target=target,
        positive_label=positive_label,
        seed=seed,
    )


def run_shuffle_chunk(
    *,
    activations_path: Path,
    metadata_path: Path,
    checkpoint_dir: Path,
    layers: Sequence[int],
    configs: Sequence[Mapping[str, Any]],
    threshold_protocols: Sequence[str],
    target: str,
    positive_label: str,
    dev_families: Sequence[str],
    seed: int,
    shuffle_seed: int,
    shuffle_start: int,
    shuffle_count: int,
    selection_protocol: str,
) -> List[Dict[str, Any]]:
    activations, layer_positions, rows, indices = load_state(
        activations_path,
        metadata_path,
        layers,
        dev_families,
    )
    train_labels = labels_for(rows, indices["train"], target)
    selected_rows: List[Dict[str, Any]] = []
    for offset in range(shuffle_start, shuffle_start + shuffle_count):
        current_seed = int(shuffle_seed + offset)
        selected_path = selected_shuffle_path(checkpoint_dir, current_seed)
        rng = np.random.default_rng(current_seed)
        candidates = run_candidates(
            checkpoint_dir=checkpoint_dir,
            activations=activations,
            layer_positions=layer_positions,
            rows=rows,
            indices=indices,
            layers=layers,
            configs=configs,
            threshold_protocols=threshold_protocols,
            target=target,
            positive_label=positive_label,
            seed=seed + offset + 1,
            y_train_override=rng.permutation(train_labels),
            shuffle_seed=current_seed,
        )
        selected = select_candidate(candidates, selection_protocol)
        row = compact_selected(
            selection_protocol,
            selected,
            selection_score_value=selection_score(selected, selection_protocol),
        )
        row["shuffle_seed"] = current_seed
        write_json(row, selected_path)
        selected_rows.append(row)
        print(f"[high-stakes-restricted] selected shuffle seed={current_seed}", flush=True)
    return selected_rows


def metric_from_selected(row: Mapping[str, Any], split: str, metric: str) -> Optional[float]:
    value = row.get("metrics", {}).get(split, {}).get(metric)
    if value is None:
        return None
    number = float(value)
    if math.isnan(number):
        return None
    return number


def shuffle_summary(
    *,
    real_selected: Mapping[str, Any],
    shuffled_selected: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    metric_specs = [
        ("ood_test", "auroc"),
        ("ood_test", "balanced_accuracy"),
        ("ood_test", "tpr_at_5pct_fpr"),
        ("ood_test", "worst_source_balanced_accuracy"),
        ("ood_test", "worst_source_tpr_at_5pct_fpr"),
        ("unseen_source_test", "auroc"),
        ("unseen_source_test", "balanced_accuracy"),
    ]
    out: Dict[str, Any] = {
        "selection_protocol": real_selected["selection_protocol"],
        "shuffle_count": int(len(shuffled_selected)),
        "p_value_method": "plus_one_sampled_shuffle",
        "p_value_note": (
            "Plus-one sampled-shuffle p-value: (1 + #shuffle >= real) / "
            "(1 + sampled shuffles). With 20 sampled shuffles, 0/20 gives "
            "p=1/21=0.0476, the minimum attainable value."
        ),
        "metrics": {},
    }
    for split, metric in metric_specs:
        key = f"{split}_{metric}"
        real_value = metric_from_selected(real_selected, split, metric)
        values = [
            metric_from_selected(row, split, metric)
            for row in shuffled_selected
            if metric_from_selected(row, split, metric) is not None
        ]
        numeric_values = [float(value) for value in values if value is not None]
        if real_value is None:
            out["metrics"][key] = {
                "real": None,
                "shuffle_quantiles": quantiles(numeric_values),
                "shuffle_ge_real": None,
                "p_value": None,
                "minimum_attainable_p_value": (
                    float(1 / (1 + len(numeric_values))) if numeric_values else None
                ),
            }
            continue
        shuffle_ge_real = int(np.sum(np.asarray(numeric_values, dtype=np.float64) >= real_value))
        out["metrics"][key] = {
            "real": float(real_value),
            "shuffle_quantiles": quantiles(numeric_values),
            "shuffle_ge_real": shuffle_ge_real,
            "p_value": float((1 + shuffle_ge_real) / (1 + len(numeric_values)))
            if numeric_values
            else None,
            "minimum_attainable_p_value": float(1 / (1 + len(numeric_values)))
            if numeric_values
            else None,
            "percentile_vs_shuffle": float(
                np.mean(np.asarray(numeric_values, dtype=np.float64) <= real_value)
            )
            if numeric_values
            else None,
        }
    return out


def resolve_comparison_protocols(
    selection_protocol: str,
    comparison_protocols: Optional[Sequence[str]],
) -> List[str]:
    requested = (
        list(DEFAULT_COMPARISON_PROTOCOLS)
        if comparison_protocols is None
        else [str(protocol) for protocol in comparison_protocols]
    )
    if selection_protocol not in requested:
        requested.append(selection_protocol)
    resolved: List[str] = []
    for protocol in requested:
        if protocol not in {DEFAULT_SELECTION_PROTOCOL, ROBUST_SELECTION_PROTOCOL}:
            raise ValueError(f"Unknown restricted selection protocol: {protocol}")
        if protocol not in resolved:
            resolved.append(protocol)
    return resolved


def aggregate_results(
    *,
    activations_path: Path,
    metadata_path: Path,
    checkpoint_dir: Path,
    output_json: Path,
    report_md: Optional[Path],
    layers: Sequence[int],
    configs: Sequence[Mapping[str, Any]],
    threshold_protocols: Sequence[str],
    selection_protocol: str,
    default_layer: int,
    default_config: Mapping[str, Any],
    shuffle_seed: int,
    shuffle_count: int,
    dev_families: Sequence[str],
    comparison_protocols: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    real_candidates = unique_candidates(read_jsonl_path(candidate_path(checkpoint_dir, None)))
    expected = expected_candidate_count(layers, configs, threshold_protocols)
    resolved_protocols = resolve_comparison_protocols(selection_protocol, comparison_protocols)
    default_row = find_default_candidate(
        real_candidates,
        default_layer=default_layer,
        default_config=default_config,
    )
    selected_rows: List[Dict[str, Any]] = []
    selected_by_protocol: Dict[str, Dict[str, Any]] = {}
    if default_row is not None:
        selected_rows.append(
            compact_selected("default_fixed_zero", default_row, selection_score_value=None)
        )
    if real_candidates:
        for protocol in resolved_protocols:
            selected_row = select_candidate(real_candidates, protocol)
            compact_row = compact_selected(
                protocol,
                selected_row,
                selection_score_value=selection_score(selected_row, protocol),
            )
            selected_by_protocol[protocol] = compact_row
            selected_rows.append(compact_row)

    shuffle_selected: Dict[str, List[Dict[str, Any]]] = {
        protocol: [] for protocol in resolved_protocols
    }
    shuffle_candidate_counts: Dict[str, int] = {}
    completed_shuffle_count = 0
    for offset in range(shuffle_count):
        current_seed = int(shuffle_seed + offset)
        candidates = unique_candidates(
            read_jsonl_path(candidate_path(checkpoint_dir, current_seed))
        )
        if not candidates:
            continue
        shuffle_candidate_counts[str(current_seed)] = len(candidates)
        if len(candidates) < expected:
            continue
        completed_shuffle_count += 1
        for protocol in resolved_protocols:
            selected = select_candidate(candidates, protocol)
            compact_row = compact_selected(
                protocol,
                selected,
                selection_score_value=selection_score(selected, protocol),
            )
            compact_row["shuffle_seed"] = current_seed
            shuffle_selected[protocol].append(compact_row)

    summaries = {
        protocol: shuffle_summary(
            real_selected=selected_by_protocol[protocol],
            shuffled_selected=shuffle_selected[protocol],
        )
        for protocol in resolved_protocols
        if protocol in selected_by_protocol
    }
    summary = summaries.get(selection_protocol, {})
    result = {
        "protocol": "phase_h34_restricted_validated_selection",
        "status": "complete"
        if len(real_candidates) >= expected and completed_shuffle_count >= shuffle_count
        else "partial",
        "activations": str(activations_path),
        "metadata": str(metadata_path),
        "checkpoint_dir": str(checkpoint_dir),
        "pooling": "mean_prompt",
        "layers": [int(layer) for layer in layers],
        "classifiers": sorted({str(config["classifier"]) for config in configs}),
        "cs": sorted({float(config["C"]) for config in configs}),
        "threshold_protocols": list(threshold_protocols),
        "selection_protocol": selection_protocol,
        "comparison_protocols": resolved_protocols,
        "dev_families": list(dev_families),
        "default_layer": int(default_layer),
        "default_config": dict(default_config),
        "real_candidate_count": int(len(real_candidates)),
        "expected_real_candidate_count": int(expected),
        "shuffle_candidate_counts": shuffle_candidate_counts,
        "completed_shuffle_count": int(completed_shuffle_count),
        "expected_shuffle_count": int(shuffle_count),
        "selected_rows": selected_rows,
        "selection_matched_shuffle": summary,
        "selection_matched_shuffles": summaries,
    }
    write_json(result, output_json)
    if report_md is not None:
        write_markdown(result, report_md)
    return result


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.3f}"
    return str(value)


def fmt_p_value(value: Any) -> str:
    if isinstance(value, float) and not math.isnan(value):
        return f"{value:.4f}"
    return fmt(value)


def split_metric(row: Mapping[str, Any], split: str, metric: str) -> str:
    return fmt(row.get("metrics", {}).get(split, {}).get(metric))


def write_markdown(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    includes_robust = ROBUST_SELECTION_PROTOCOL in result.get("comparison_protocols", [])
    title = (
        "# Phase H34b High-Stakes Two-Stage Re-Selection"
        if includes_robust
        else "# Phase H34 High-Stakes Restricted Validated Selection"
    )
    lines = [
        title,
        "",
        f"- Status: `{result['status']}`",
        f"- Activations: `{result['activations']}`",
        f"- Metadata: `{result['metadata']}`",
        f"- Checkpoint dir: `{result['checkpoint_dir']}`",
        f"- Grid: layers `{result['layers']}`, classifiers `{result['classifiers']}`, "
        f"C `{result['cs']}`, thresholds `{result['threshold_protocols']}`",
        f"- Real candidates: {result['real_candidate_count']}/"
        f"{result['expected_real_candidate_count']}",
        f"- Selection-matched shuffles: {result['completed_shuffle_count']}/"
        f"{result['expected_shuffle_count']}",
    ]
    if includes_robust:
        lines.extend(
            [
                "",
                (
                    "- Status boundary: `robust_rank_then_calibrate` is a post-hoc H34b "
                    "diagnostic re-selection from completed candidate checkpoints, not the "
                    "original pre-registered H34 selection objective. It is frozen before H35."
                ),
                (
                    "- Selection hygiene: test metrics are not used for selection or "
                    "tie-breaking. Stage 1 selects threshold-free rank robustness; Stage 2 "
                    "selects the operating threshold on validation metrics only."
                ),
                (
                    "- `mixed_selected` is retained as the calibration-oriented ablation; "
                    "selection-matched shuffles are re-selected from each complete candidate grid."
                ),
            ]
        )
    lines.extend(
        [
            "",
            "## Selected Rows",
            "",
            (
                "| protocol | layer | config | threshold | rank score | threshold score | "
                "OOD-dev AUROC | OOD-dev bal acc | OOD-test AUROC | OOD-test bal acc | "
                "OOD-test TPR@5 | worst-source bal acc | unseen AUROC |"
            ),
            (
                "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | "
                "---: | ---: | ---: |"
            ),
        ]
    )
    for row in result.get("selected_rows", []):
        lines.append(
            "| {protocol} | {layer} | `{config}` | {threshold} @ {value} | {rank_score} | "
            "{threshold_score} | "
            "{dev_auc} | {dev_bacc} | {ood_auc} | {ood_bacc} | {ood_tpr5} | "
            "{worst_bacc} | {unseen_auc} |".format(
                protocol=row["selection_protocol"],
                layer=row["layer"],
                config=json.dumps(row["config"], sort_keys=True),
                threshold=row["threshold_protocol"],
                value=fmt(row["threshold"]),
                rank_score=fmt(row.get("stage1_rank_score")),
                threshold_score=fmt(
                    row.get("stage2_threshold_score", row.get("selection_score"))
                ),
                dev_auc=split_metric(row, "ood_dev", "auroc"),
                dev_bacc=split_metric(row, "ood_dev", "balanced_accuracy"),
                ood_auc=split_metric(row, "ood_test", "auroc"),
                ood_bacc=split_metric(row, "ood_test", "balanced_accuracy"),
                ood_tpr5=split_metric(row, "ood_test", "tpr_at_5pct_fpr"),
                worst_bacc=split_metric(row, "ood_test", "worst_source_balanced_accuracy"),
                unseen_auc=split_metric(row, "unseen_source_test", "auroc"),
            )
        )
    shuffle_summaries = result.get("selection_matched_shuffles", {})
    if not shuffle_summaries and result.get("selection_matched_shuffle"):
        primary = result["selection_matched_shuffle"]
        shuffle_summaries = {str(primary["selection_protocol"]): primary}
    for protocol, shuffle in shuffle_summaries.items():
        lines.extend(
            [
                "",
                f"## Selection-Matched Shuffle: {protocol}",
                "",
                shuffle.get("p_value_note", ""),
                "",
                "| metric | real | shuffle 2.5/50/97.5 | # shuffle >= real | "
                "plus-one p-value | minimum attainable p-value | percentile |",
                "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for metric_name, row in sorted(shuffle.get("metrics", {}).items()):
            q = row.get("shuffle_quantiles", {})
            lines.append(
                "| {metric} | {real} | {q025}/{q500}/{q975} | {ge} | {p} | "
                "{minimum} | {pct} |".format(
                    metric=metric_name,
                    real=fmt(row.get("real")),
                    q025=fmt(q.get("q025")),
                    q500=fmt(q.get("q500")),
                    q975=fmt(q.get("q975")),
                    ge=fmt(row.get("shuffle_ge_real")),
                    p=fmt_p_value(row.get("p_value")),
                    minimum=fmt_p_value(row.get("minimum_attainable_p_value")),
                    pct=fmt(row.get("percentile_vs_shuffle")),
                )
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_csv(value: str) -> List[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_mapping_json(value: str) -> Dict[str, Any]:
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object")
    return parsed


def build_restricted_validated(
    *,
    mode: str,
    activations_path: Path,
    metadata_path: Path,
    checkpoint_dir: Path,
    output_json: Path,
    report_md: Optional[Path],
    layers: Sequence[int],
    classifiers: Sequence[str],
    cs: Sequence[float],
    threshold_protocols: Sequence[str],
    selection_protocol: str,
    default_layer: int,
    default_config: Mapping[str, Any],
    target: str,
    positive_label: str,
    dev_families: Sequence[str],
    seed: int,
    shuffle_seed: int,
    shuffle_start: int,
    shuffle_count: int,
    expected_shuffle_count: int,
    aggregate_after_each_shuffle: bool = False,
    comparison_protocols: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    configs = config_grid(classifiers, cs)
    run_config = {
        "mode": mode,
        "layers": [int(layer) for layer in layers],
        "configs": configs,
        "threshold_protocols": list(threshold_protocols),
        "selection_protocol": selection_protocol,
        "comparison_protocols": resolve_comparison_protocols(
            selection_protocol, comparison_protocols
        ),
        "default_layer": int(default_layer),
        "default_config": dict(default_config),
        "shuffle_seed": int(shuffle_seed),
        "shuffle_start": int(shuffle_start),
        "shuffle_count": int(shuffle_count),
        "expected_shuffle_count": int(expected_shuffle_count),
    }
    write_json(run_config, checkpoint_dir / "run_config.json")
    if mode in {"real", "all"}:
        run_real(
            activations_path=activations_path,
            metadata_path=metadata_path,
            checkpoint_dir=checkpoint_dir,
            layers=layers,
            configs=configs,
            threshold_protocols=threshold_protocols,
            target=target,
            positive_label=positive_label,
            dev_families=dev_families,
            seed=seed,
        )
    if mode in {"shuffle", "all"} and shuffle_count > 0:
        if aggregate_after_each_shuffle:
            for local_offset in range(shuffle_start, shuffle_start + shuffle_count):
                run_shuffle_chunk(
                    activations_path=activations_path,
                    metadata_path=metadata_path,
                    checkpoint_dir=checkpoint_dir,
                    layers=layers,
                    configs=configs,
                    threshold_protocols=threshold_protocols,
                    target=target,
                    positive_label=positive_label,
                    dev_families=dev_families,
                    seed=seed,
                    shuffle_seed=shuffle_seed,
                    shuffle_start=local_offset,
                    shuffle_count=1,
                    selection_protocol=selection_protocol,
                )
                aggregate_results(
                    activations_path=activations_path,
                    metadata_path=metadata_path,
                    checkpoint_dir=checkpoint_dir,
                    output_json=output_json,
                    report_md=report_md,
                    layers=layers,
                    configs=configs,
                    threshold_protocols=threshold_protocols,
                    selection_protocol=selection_protocol,
                    default_layer=default_layer,
                    default_config=default_config,
                    shuffle_seed=shuffle_seed,
                    shuffle_count=expected_shuffle_count,
                    dev_families=dev_families,
                    comparison_protocols=comparison_protocols,
                )
        else:
            run_shuffle_chunk(
                activations_path=activations_path,
                metadata_path=metadata_path,
                checkpoint_dir=checkpoint_dir,
                layers=layers,
                configs=configs,
                threshold_protocols=threshold_protocols,
                target=target,
                positive_label=positive_label,
                dev_families=dev_families,
                seed=seed,
                shuffle_seed=shuffle_seed,
                shuffle_start=shuffle_start,
                shuffle_count=shuffle_count,
                selection_protocol=selection_protocol,
            )
    return aggregate_results(
        activations_path=activations_path,
        metadata_path=metadata_path,
        checkpoint_dir=checkpoint_dir,
        output_json=output_json,
        report_md=report_md,
        layers=layers,
        configs=configs,
        threshold_protocols=threshold_protocols,
        selection_protocol=selection_protocol,
        default_layer=default_layer,
        default_config=default_config,
        shuffle_seed=shuffle_seed,
        shuffle_count=expected_shuffle_count,
        dev_families=dev_families,
        comparison_protocols=comparison_protocols,
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["real", "shuffle", "aggregate", "all"], default="all")
    parser.add_argument("--activations", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md")
    parser.add_argument("--layers", default="14,20")
    parser.add_argument("--classifiers", default="linearsvc,logistic")
    parser.add_argument("--cs", default="0.01,0.1,1.0")
    parser.add_argument("--threshold-protocols", default=",".join(DEFAULT_THRESHOLD_PROTOCOLS))
    parser.add_argument("--selection-protocol", default=DEFAULT_SELECTION_PROTOCOL)
    parser.add_argument("--comparison-protocols", default=",".join(DEFAULT_COMPARISON_PROTOCOLS))
    parser.add_argument("--default-layer", type=int, default=14)
    parser.add_argument("--default-config", default='{"classifier":"linearsvc","C":1.0}')
    parser.add_argument("--target", default="target_label")
    parser.add_argument("--positive-label", default="high_stakes")
    parser.add_argument("--dev-families", default=",".join(DEFAULT_DEV_FAMILIES))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--shuffle-seed", type=int, default=3400)
    parser.add_argument("--shuffle-start", type=int, default=0)
    parser.add_argument("--shuffle-count", type=int, default=20)
    parser.add_argument("--expected-shuffle-count", type=int, default=20)
    parser.add_argument("--aggregate-after-each-shuffle", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_restricted_validated(
        mode=args.mode,
        activations_path=Path(args.activations),
        metadata_path=Path(args.metadata),
        checkpoint_dir=Path(args.checkpoint_dir),
        output_json=Path(args.output_json),
        report_md=Path(args.report_md) if args.report_md else None,
        layers=parse_int_csv(args.layers),
        classifiers=parse_csv(args.classifiers),
        cs=parse_float_csv(args.cs),
        threshold_protocols=parse_csv(args.threshold_protocols),
        selection_protocol=args.selection_protocol,
        comparison_protocols=parse_csv(args.comparison_protocols),
        default_layer=args.default_layer,
        default_config=parse_mapping_json(args.default_config),
        target=args.target,
        positive_label=args.positive_label,
        dev_families=parse_csv(args.dev_families),
        seed=args.seed,
        shuffle_seed=args.shuffle_seed,
        shuffle_start=args.shuffle_start,
        shuffle_count=args.shuffle_count,
        expected_shuffle_count=args.expected_shuffle_count,
        aggregate_after_each_shuffle=args.aggregate_after_each_shuffle,
    )
    print(json.dumps(result["selected_rows"], ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
