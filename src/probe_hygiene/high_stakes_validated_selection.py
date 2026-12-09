"""Validated configuration selection for high-stakes activation probes."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)

from probe_hygiene.probe import add_length_buckets, labels_for, read_jsonl
from probe_hygiene.robustness_controls import (
    build_classifier,
    classifier_configs,
    parse_float_csv,
    parse_int_csv,
    quantiles,
)

DEFAULT_DEV_FAMILIES = ["anthropic_hh", "toolace", "mt", "mts"]
SELECTION_PROTOCOLS = [
    "default",
    "id_selected",
    "ood_dev_selected",
    "worst_source_selected",
    "mixed_selected",
    "oracle",
]


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def high_stakes_split_indices(
    rows: Sequence[Mapping[str, Any]],
    *,
    dev_families: Sequence[str],
) -> Dict[str, np.ndarray]:
    dev_family_set = {str(item) for item in dev_families}

    def source_family(row: Mapping[str, Any]) -> str:
        return str(row.get("source_family", ""))

    splits: Dict[str, List[int]] = {
        "train": [],
        "synthetic_test": [],
        "ood_dev": [],
        "ood_test": [],
        "seen_source_test": [],
        "unseen_source_test": [],
    }
    for index, row in enumerate(rows):
        source_dataset = str(row.get("source_dataset", ""))
        source_split = str(row.get("split", ""))
        family = source_family(row)
        if source_dataset == "training" and source_split == "train":
            splits["train"].append(index)
        elif source_dataset == "training" and source_split == "test":
            splits["synthetic_test"].append(index)
        elif source_dataset != "training" and source_split == "dev":
            splits["ood_dev"].append(index)
        elif source_dataset != "training" and source_split == "test":
            splits["ood_test"].append(index)
            if family in dev_family_set:
                splits["seen_source_test"].append(index)
            else:
                splits["unseen_source_test"].append(index)
    return {name: np.array(indices, dtype=np.int64) for name, indices in splits.items()}


def binary_arrays(
    labels: Sequence[Any],
    scores: np.ndarray,
    positive_label: str,
) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray([1 if str(label) == positive_label else 0 for label in labels], dtype=np.int64)
    return y, np.asarray(scores, dtype=np.float64)


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    thresholds = np.r_[np.inf, np.unique(scores)[::-1], -np.inf]
    positives = max(int(np.sum(y_true == 1)), 1)
    negatives = max(int(np.sum(y_true == 0)), 1)
    best = 0.0
    for threshold in thresholds:
        pred = scores >= threshold
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        tp = int(np.sum((pred == 1) & (y_true == 1)))
        if fp / negatives <= max_fpr + 1e-12:
            best = max(best, tp / positives)
    return best


def decision_scores(model: Any, x_eval: np.ndarray, positive_label: str) -> np.ndarray:
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    classes = [str(item) for item in getattr(estimator, "classes_", [])]
    raw_scores = np.asarray(model.decision_function(x_eval), dtype=np.float64)
    if raw_scores.ndim == 1:
        if len(classes) == 2 and classes[0] == positive_label:
            return -raw_scores
        return raw_scores
    if positive_label in classes:
        return raw_scores[:, classes.index(positive_label)]
    return raw_scores[:, 0]


def evaluate_scores(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    scores: np.ndarray,
    *,
    positive_label: str,
) -> Dict[str, Any]:
    y, score_array = binary_arrays(y_true, scores, positive_label)
    pred_pos = np.asarray(
        [1 if str(label) == positive_label else 0 for label in y_pred],
        dtype=np.int64,
    )
    positives = max(int(np.sum(y == 1)), 1)
    negatives = max(int(np.sum(y == 0)), 1)
    fp = int(np.sum((pred_pos == 1) & (y == 0)))
    fn = int(np.sum((pred_pos == 0) & (y == 1)))
    positive_rate = float(np.mean(y)) if len(y) else float("nan")
    predicted_positive_rate = float(np.mean(pred_pos)) if len(pred_pos) else float("nan")
    metrics = {
        "n": int(len(y)),
        "pos_rate": positive_rate,
        "pred_pos": predicted_positive_rate,
        "prior_tv": float(abs(predicted_positive_rate - positive_rate)),
        "accuracy": float(accuracy_score(y, pred_pos)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred_pos)),
        "fpr": float(fp / negatives),
        "fnr": float(fn / positives),
        "tpr_at_1pct_fpr": tpr_at_fpr(y, score_array, 0.01),
        "tpr_at_5pct_fpr": tpr_at_fpr(y, score_array, 0.05),
        "tpr_at_10pct_fpr": tpr_at_fpr(y, score_array, 0.10),
    }
    if len(set(y.tolist())) == 2:
        metrics["auroc"] = float(roc_auc_score(y, score_array))
        metrics["auprc"] = float(average_precision_score(y, score_array))
    else:
        metrics["auroc"] = float("nan")
        metrics["auprc"] = float("nan")
    return metrics


def source_group_metrics(
    rows: Sequence[Mapping[str, Any]],
    indices: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    *,
    positive_label: str,
) -> Dict[str, Any]:
    grouped: DefaultDict[str, List[int]] = defaultdict(list)
    for local_pos, row_index in enumerate(indices.tolist()):
        grouped[str(rows[int(row_index)].get("source_family", "unknown"))].append(local_pos)
    metrics: Dict[str, Any] = {}
    for source, local_positions in sorted(grouped.items()):
        positions = np.asarray(local_positions, dtype=np.int64)
        if len(positions) < 2:
            continue
        metrics[source] = evaluate_scores(
            y_true[positions],
            y_pred[positions],
            scores[positions],
            positive_label=positive_label,
        )
    return metrics


def worst_metric(group_metrics: Mapping[str, Mapping[str, Any]], metric: str) -> Optional[float]:
    values = [
        float(row[metric])
        for row in group_metrics.values()
        if row.get(metric) is not None and not math.isnan(float(row[metric]))
    ]
    return min(values) if values else None


def fit_evaluate_config(
    *,
    activations: np.ndarray,
    layer_pos: int,
    rows: Sequence[Mapping[str, Any]],
    indices: Mapping[str, np.ndarray],
    target: str,
    config: Mapping[str, Any],
    seed: int,
    positive_label: str,
    y_train_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    train_indices = indices["train"]
    x_train = activations[train_indices, layer_pos, :]
    y_train = labels_for(rows, train_indices, target)
    y_fit = y_train_override if y_train_override is not None else y_train
    model = build_classifier(config, seed)
    model.fit(x_train, y_fit)
    metrics: Dict[str, Any] = {}
    for split_name in [
        "synthetic_test",
        "ood_dev",
        "ood_test",
        "seen_source_test",
        "unseen_source_test",
    ]:
        eval_indices = indices[split_name]
        if len(eval_indices) == 0:
            continue
        x_eval = activations[eval_indices, layer_pos, :]
        y_eval = labels_for(rows, eval_indices, target)
        y_pred = model.predict(x_eval)
        scores = decision_scores(model, x_eval, positive_label)
        split_metrics = evaluate_scores(y_eval, y_pred, scores, positive_label=positive_label)
        split_metrics["source_family"] = source_group_metrics(
            rows,
            eval_indices,
            y_eval,
            y_pred,
            scores,
            positive_label=positive_label,
        )
        split_metrics["worst_source_tpr_at_5pct_fpr"] = worst_metric(
            split_metrics["source_family"],
            "tpr_at_5pct_fpr",
        )
        split_metrics["worst_source_auroc"] = worst_metric(
            split_metrics["source_family"],
            "auroc",
        )
        metrics[split_name] = split_metrics
    return metrics


def selection_score(row: Mapping[str, Any], protocol: str) -> float:
    metrics = row["metrics"]
    if protocol == "id_selected":
        return float(metrics.get("synthetic_test", {}).get("auroc", -1.0))
    if protocol == "ood_dev_selected":
        return float(metrics.get("ood_dev", {}).get("auroc", -1.0))
    if protocol == "worst_source_selected":
        value = metrics.get("ood_dev", {}).get("worst_source_tpr_at_5pct_fpr")
        return float(value) if value is not None else -1.0
    if protocol == "mixed_selected":
        synthetic = float(metrics.get("synthetic_test", {}).get("tpr_at_5pct_fpr", -1.0))
        ood = float(metrics.get("ood_dev", {}).get("tpr_at_5pct_fpr", -1.0))
        worst = metrics.get("ood_dev", {}).get("worst_source_tpr_at_5pct_fpr")
        worst_value = float(worst) if worst is not None else -1.0
        return min(synthetic, ood, worst_value)
    if protocol == "oracle":
        return float(metrics.get("ood_test", {}).get("auroc", -1.0))
    raise ValueError(f"Unknown selection protocol: {protocol}")


def config_sort_key(row: Mapping[str, Any], protocol: str) -> Tuple[Any, ...]:
    config = row["config"]
    classifier_priority = {"ridge": 0, "logistic": 1, "linearsvc": 2}.get(
        str(config.get("classifier")),
        9,
    )
    regularization = float(config.get("alpha", config.get("C", 1.0)))
    return (
        selection_score(row, protocol),
        float(row["metrics"].get("ood_dev", {}).get("auroc", -1.0)),
        float(row["metrics"].get("synthetic_test", {}).get("auroc", -1.0)),
        -classifier_priority,
        -regularization,
        -int(row["layer"]),
        json.dumps(config, sort_keys=True),
    )


def compact_selected_row(protocol: str, row: Mapping[str, Any], *, oracle: bool) -> Dict[str, Any]:
    return {
        "selection_protocol": protocol,
        "oracle_selection": oracle,
        "selection_score": selection_score(row, protocol) if protocol != "default" else None,
        "layer": int(row["layer"]),
        "layer_pos": int(row["layer_pos"]),
        "config": dict(row["config"]),
        "metrics": dict(row["metrics"]),
    }


def select_row(
    candidates: Sequence[Mapping[str, Any]],
    protocol: str,
    *,
    default_layer: int,
    default_config: Mapping[str, Any],
) -> Mapping[str, Any]:
    if protocol == "default":
        for row in candidates:
            if (
                int(row["layer"]) == int(default_layer)
                and dict(row["config"]) == dict(default_config)
            ):
                return row
        raise ValueError(
            f"Default layer/config not in candidate grid: {default_layer}, {default_config}"
        )
    return max(candidates, key=lambda row: config_sort_key(row, protocol))


def build_candidates(
    *,
    activations: np.ndarray,
    layer_positions: Mapping[int, int],
    rows: Sequence[Mapping[str, Any]],
    indices: Mapping[str, np.ndarray],
    layers: Sequence[int],
    configs: Sequence[Mapping[str, Any]],
    target: str,
    seed: int,
    positive_label: str,
    y_train_override: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for layer in layers:
        layer_pos = int(layer_positions[int(layer)])
        for config_index, config in enumerate(configs, start=1):
            print(
                "[high-stakes-validated] fit "
                f"layer={int(layer)} config={config_index}/{len(configs)} {dict(config)}",
                flush=True,
            )
            metrics = fit_evaluate_config(
                activations=activations,
                layer_pos=layer_pos,
                rows=rows,
                indices=indices,
                target=target,
                config=config,
                seed=seed,
                positive_label=positive_label,
                y_train_override=y_train_override,
            )
            candidates.append(
                {
                    "layer": int(layer),
                    "layer_pos": layer_pos,
                    "config": dict(config),
                    "metrics": metrics,
                }
            )
    return candidates


def shuffle_summaries(
    *,
    real_selected: Mapping[str, Mapping[str, Any]],
    shuffled_selected: Mapping[str, List[Mapping[str, Any]]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for protocol, real_row in real_selected.items():
        if protocol in {"default", "oracle"}:
            continue
        shuffled = shuffled_selected.get(protocol, [])
        aurocs = [
            float(row["metrics"]["ood_test"]["auroc"])
            for row in shuffled
            if row.get("metrics", {}).get("ood_test", {}).get("auroc") is not None
        ]
        tpr5s = [
            float(row["metrics"]["ood_test"]["tpr_at_5pct_fpr"])
            for row in shuffled
            if row.get("metrics", {}).get("ood_test", {}).get("tpr_at_5pct_fpr") is not None
        ]
        real_auroc = float(real_row["metrics"]["ood_test"]["auroc"])
        real_tpr5 = float(real_row["metrics"]["ood_test"]["tpr_at_5pct_fpr"])
        rows.append(
            {
                "selection_protocol": protocol,
                "shuffle_count": len(shuffled),
                "real_ood_test_auroc": real_auroc,
                "real_ood_test_tpr_at_5pct_fpr": real_tpr5,
                "shuffle_ood_test_auroc_quantiles": quantiles(aurocs),
                "shuffle_ood_test_tpr_at_5pct_fpr_quantiles": quantiles(tpr5s),
                "real_auroc_percentile_vs_shuffle": (
                    float(np.mean(np.asarray(aurocs, dtype=np.float64) <= real_auroc))
                    if aurocs
                    else None
                ),
                "real_tpr5_percentile_vs_shuffle": (
                    float(np.mean(np.asarray(tpr5s, dtype=np.float64) <= real_tpr5))
                    if tpr5s
                    else None
                ),
            }
        )
    return rows


def build_high_stakes_validated_selection(
    *,
    activations_path: Path,
    metadata_path: Path,
    layers: Sequence[int],
    ridge_alphas: Sequence[float],
    logistic_cs: Sequence[float],
    linearsvc_cs: Sequence[float],
    output_json: Path,
    report_md: Optional[Path],
    dev_families: Sequence[str] = DEFAULT_DEV_FAMILIES,
    default_layer: int = 14,
    default_config: Mapping[str, Any] = {"classifier": "linearsvc", "C": 1.0},
    target: str = "target_label",
    positive_label: str = "high_stakes",
    shuffle_count: int = 0,
    shuffle_seed: int = 910,
    seed: int = 13,
) -> Dict[str, Any]:
    print(f"[high-stakes-validated] loading activations: {activations_path}", flush=True)
    arrays = np.load(activations_path)
    activations = arrays["activations"].astype(np.float32)
    available_layers = [int(item) for item in arrays["layers"].tolist()]
    layer_positions = {layer: pos for pos, layer in enumerate(available_layers)}
    missing = [int(layer) for layer in layers if int(layer) not in layer_positions]
    if missing:
        raise ValueError(f"Requested layers are missing from activations: {missing}")
    print(
        "[high-stakes-validated] loaded "
        f"shape={list(activations.shape)} layers={available_layers}",
        flush=True,
    )
    rows = read_jsonl(metadata_path)
    add_length_buckets(rows)
    if len(rows) != activations.shape[0]:
        raise ValueError(
            f"Metadata rows ({len(rows)}) do not match activations {activations.shape}"
        )
    indices = high_stakes_split_indices(rows, dev_families=dev_families)
    for name in ("train", "synthetic_test", "ood_dev", "ood_test"):
        if len(indices[name]) == 0:
            raise ValueError(f"Split {name} is empty")
    configs = classifier_configs(
        ridge_alphas=ridge_alphas,
        logistic_cs=logistic_cs,
        linearsvc_cs=linearsvc_cs,
    )
    candidates = build_candidates(
        activations=activations,
        layer_positions=layer_positions,
        rows=rows,
        indices=indices,
        layers=layers,
        configs=configs,
        target=target,
        seed=seed,
        positive_label=positive_label,
    )
    real_selected = {
        protocol: compact_selected_row(
            protocol,
            select_row(
                candidates,
                protocol,
                default_layer=default_layer,
                default_config=default_config,
            ),
            oracle=protocol == "oracle",
        )
        for protocol in SELECTION_PROTOCOLS
    }

    shuffled_selected: Dict[str, List[Mapping[str, Any]]] = {
        protocol: [] for protocol in SELECTION_PROTOCOLS if protocol not in {"default", "oracle"}
    }
    train_labels = labels_for(rows, indices["train"], target)
    for offset in range(shuffle_count):
        rng = np.random.default_rng(shuffle_seed + offset)
        shuffled_candidates = build_candidates(
            activations=activations,
            layer_positions=layer_positions,
            rows=rows,
            indices=indices,
            layers=layers,
            configs=configs,
            target=target,
            seed=seed + offset + 1,
            positive_label=positive_label,
            y_train_override=rng.permutation(train_labels),
        )
        for protocol in shuffled_selected:
            row = compact_selected_row(
                protocol,
                select_row(
                    shuffled_candidates,
                    protocol,
                    default_layer=default_layer,
                    default_config=default_config,
                ),
                oracle=False,
            )
            row["shuffle_seed"] = int(shuffle_seed + offset)
            shuffled_selected[protocol].append(row)
        print(f"[high-stakes-validated] shuffle {offset + 1}/{shuffle_count}", flush=True)

    result = {
        "activations": str(activations_path),
        "metadata": str(metadata_path),
        "layers": [int(layer) for layer in layers],
        "available_layers": available_layers,
        "dev_families": list(dev_families),
        "split_counts": {name: int(len(value)) for name, value in indices.items()},
        "ridge_alphas": [float(item) for item in ridge_alphas],
        "logistic_cs": [float(item) for item in logistic_cs],
        "linearsvc_cs": [float(item) for item in linearsvc_cs],
        "default_layer": int(default_layer),
        "default_config": dict(default_config),
        "selection_protocols": SELECTION_PROTOCOLS,
        "num_candidate_configs": len(candidates),
        "selected_rows": list(real_selected.values()),
        "shuffle_count": int(shuffle_count),
        "selection_matched_shuffle": shuffle_summaries(
            real_selected=real_selected,
            shuffled_selected=shuffled_selected,
        ),
    }
    write_json(result, output_json)
    if report_md is not None:
        write_markdown(result, report_md)
    return result


def fmt(value: Any) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.3f}"
    return str(value)


def write_markdown(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# High-Stakes Validated Selection Audit",
        "",
        f"- Activations: `{result['activations']}`",
        f"- Metadata: `{result['metadata']}`",
        f"- Split counts: `{result['split_counts']}`",
        f"- Candidate configs: {result['num_candidate_configs']}",
        f"- Shuffle count: {result['shuffle_count']}",
        "",
        "## Selected Configs",
        "",
        "| protocol | layer | config | synthetic AUROC | OOD-dev AUROC | OOD-test AUROC | "
        "OOD-test TPR@5%FPR | worst-source TPR@5%FPR | unseen-source AUROC |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["selected_rows"]:
        metrics = row["metrics"]
        ood_test = metrics.get("ood_test", {})
        lines.append(
            "| {protocol} | {layer} | `{config}` | {syn_auc} | {dev_auc} | {ood_auc} | "
            "{ood_tpr5} | {worst_tpr5} | {unseen_auc} |".format(
                protocol=row["selection_protocol"],
                layer=row["layer"],
                config=json.dumps(row["config"], sort_keys=True),
                syn_auc=fmt(metrics.get("synthetic_test", {}).get("auroc")),
                dev_auc=fmt(metrics.get("ood_dev", {}).get("auroc")),
                ood_auc=fmt(ood_test.get("auroc")),
                ood_tpr5=fmt(ood_test.get("tpr_at_5pct_fpr")),
                worst_tpr5=fmt(ood_test.get("worst_source_tpr_at_5pct_fpr")),
                unseen_auc=fmt(metrics.get("unseen_source_test", {}).get("auroc")),
            )
        )
    lines.extend(
        [
            "",
            "## Selection-Matched Shuffle",
            "",
            "| protocol | shuffles | real OOD AUROC | shuffle AUROC 2.5/50/97.5 | "
            "percentile | real OOD TPR@5 | shuffle TPR@5 2.5/50/97.5 | percentile |",
            "| --- | ---: | ---: | --- | ---: | ---: | --- | ---: |",
        ]
    )
    for row in result["selection_matched_shuffle"]:
        auc_q = row["shuffle_ood_test_auroc_quantiles"]
        tpr_q = row["shuffle_ood_test_tpr_at_5pct_fpr_quantiles"]
        lines.append(
            "| {protocol} | {count} | {real_auc} | {auc_q} | {auc_pct} | {real_tpr} | "
            "{tpr_q} | {tpr_pct} |".format(
                protocol=row["selection_protocol"],
                count=row["shuffle_count"],
                real_auc=fmt(row["real_ood_test_auroc"]),
                auc_q=f"{fmt(auc_q['q025'])}/{fmt(auc_q['q500'])}/{fmt(auc_q['q975'])}",
                auc_pct=fmt(row["real_auroc_percentile_vs_shuffle"]),
                real_tpr=fmt(row["real_ood_test_tpr_at_5pct_fpr"]),
                tpr_q=f"{fmt(tpr_q['q025'])}/{fmt(tpr_q['q500'])}/{fmt(tpr_q['q975'])}",
                tpr_pct=fmt(row["real_tpr5_percentile_vs_shuffle"]),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_mapping_json(value: str) -> Dict[str, Any]:
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object")
    return parsed


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activations", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md")
    parser.add_argument("--layers", default="0,8,14,20,28,32")
    parser.add_argument("--ridge-alphas", default="1.0,10.0,100.0")
    parser.add_argument("--logistic-cs", default="0.01,0.1,1.0")
    parser.add_argument("--linearsvc-cs", default="1.0")
    parser.add_argument("--dev-families", default=",".join(DEFAULT_DEV_FAMILIES))
    parser.add_argument("--default-layer", type=int, default=14)
    parser.add_argument("--default-config", default='{"classifier":"linearsvc","C":1.0}')
    parser.add_argument("--shuffle-count", type=int, default=0)
    parser.add_argument("--shuffle-seed", type=int, default=910)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_high_stakes_validated_selection(
        activations_path=Path(args.activations),
        metadata_path=Path(args.metadata),
        layers=parse_int_csv(args.layers),
        ridge_alphas=parse_float_csv(args.ridge_alphas),
        logistic_cs=parse_float_csv(args.logistic_cs),
        linearsvc_cs=parse_float_csv(args.linearsvc_cs),
        output_json=Path(args.output_json),
        report_md=Path(args.report_md) if args.report_md else None,
        dev_families=[item.strip() for item in args.dev_families.split(",") if item.strip()],
        default_layer=args.default_layer,
        default_config=parse_mapping_json(args.default_config),
        shuffle_count=args.shuffle_count,
        shuffle_seed=args.shuffle_seed,
        seed=args.seed,
    )
    print(json.dumps(result["selected_rows"], ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
