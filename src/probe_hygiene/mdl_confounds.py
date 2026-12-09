"""MDL-style confound ranking from cached activations and metadata."""

from __future__ import annotations

import argparse
import json
import math
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from probe_hygiene.activations import read_jsonl
from probe_hygiene.confound_ranking import clamp01, parse_labeled_path
from probe_hygiene.probe import add_length_buckets, labels_for


DEFAULT_BOUNDARY_FRACTIONS = (0.10, 0.20, 0.40, 0.70, 1.00)


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def parse_int_csv(value: str) -> List[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_csv(value: str) -> List[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _valid_indices_for_labels(labels: np.ndarray) -> np.ndarray:
    return np.array([index for index, label in enumerate(labels) if str(label) != ""], dtype=np.int64)


def _boundaries(n_rows: int, fractions: Sequence[float]) -> List[int]:
    raw = [0]
    for fraction in fractions:
        raw.append(int(round(float(fraction) * n_rows)))
    raw.append(n_rows)
    cleaned = sorted(set(max(0, min(n_rows, value)) for value in raw))
    return [value for value in cleaned if value == 0 or value > cleaned[0]]


def mistake_codelength_bits(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: Sequence[str],
    epsilon: float,
) -> float:
    class_count = max(2, len(classes))
    correct_bits = -math.log2(max(1e-12, 1.0 - epsilon))
    wrong_bits = -math.log2(max(1e-12, epsilon / float(class_count - 1)))
    correct = y_true == y_pred
    return float(np.sum(np.where(correct, correct_bits, wrong_bits)))


def uniform_codelength_bits(n_rows: int, class_count: int) -> float:
    return float(n_rows) * math.log2(max(2, class_count))


def safe_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return float(balanced_accuracy_score(y_true, y_pred))


def _fit_hidden_classifier(x_train: np.ndarray, y_train: np.ndarray, seed: int) -> Any:
    model = make_pipeline(
        StandardScaler(),
        RidgeClassifier(alpha=1.0, class_weight="balanced"),
    )
    model.fit(x_train, y_train)
    return model


def _metadata_majority_predict(
    rows: Sequence[Mapping[str, Any]],
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    feature: str,
    target: str,
) -> np.ndarray:
    y_train = labels_for(rows, train_indices, target)
    global_majority = Counter(y_train).most_common(1)[0][0]
    value_counts: Dict[str, Counter] = {}
    for index, label in zip(train_indices, y_train):
        value = str(rows[int(index)].get(feature, ""))
        value_counts.setdefault(value, Counter())[label] += 1
    value_to_label = {
        value: counts.most_common(1)[0][0] for value, counts in value_counts.items()
    }
    return np.array(
        [
            value_to_label.get(str(rows[int(index)].get(feature, "")), global_majority)
            for index in test_indices
        ]
    )


def prequential_codelength(
    labels: np.ndarray,
    predictor_kind: str,
    seed: int,
    epsilon: float,
    boundary_fractions: Sequence[float] = DEFAULT_BOUNDARY_FRACTIONS,
    features: Optional[np.ndarray] = None,
    rows: Optional[Sequence[Mapping[str, Any]]] = None,
    metadata_feature: Optional[str] = None,
    target: Optional[str] = None,
) -> Dict[str, Any]:
    valid_indices = _valid_indices_for_labels(labels)
    if len(valid_indices) < 6:
        raise ValueError("Need at least 6 labeled rows for prequential scoring")
    labels = labels[valid_indices]
    classes = sorted(set(labels.tolist()))
    if len(classes) < 2:
        raise ValueError("Need at least two classes for prequential scoring")

    rng = np.random.default_rng(seed)
    order = valid_indices[rng.permutation(len(valid_indices))]
    bounds = _boundaries(len(order), boundary_fractions)
    if len(bounds) < 3:
        raise ValueError("Not enough prequential boundaries")

    class_count = len(classes)
    total_bits = 0.0
    total_uniform_bits = 0.0
    total_eval = 0
    weighted_accuracy = 0.0
    weighted_balanced_accuracy = 0.0
    blocks: List[Dict[str, Any]] = []

    first_end = bounds[1]
    first_labels = labels_for_index_subset(labels, valid_indices, order[:first_end])
    first_bits = uniform_codelength_bits(len(first_labels), class_count)
    total_bits += first_bits
    total_uniform_bits += first_bits
    total_eval += len(first_labels)
    blocks.append(
        {
            "block": 0,
            "train_n": 0,
            "test_n": int(len(first_labels)),
            "coded_with": "uniform",
            "bits": float(first_bits),
            "uniform_bits": float(first_bits),
            "accuracy": 1.0 / float(class_count),
            "balanced_accuracy": 1.0 / float(class_count),
        }
    )

    label_by_global = {int(index): str(label) for index, label in zip(valid_indices, labels)}
    for block_id in range(1, len(bounds) - 1):
        train_global = order[: bounds[block_id]]
        test_global = order[bounds[block_id] : bounds[block_id + 1]]
        if len(test_global) == 0:
            continue
        y_train = np.array([label_by_global[int(index)] for index in train_global])
        y_test = np.array([label_by_global[int(index)] for index in test_global])
        uniform_bits = uniform_codelength_bits(len(y_test), class_count)
        if len(set(y_train.tolist())) < 2:
            y_pred = np.array([Counter(y_train).most_common(1)[0][0]] * len(y_test))
            coded_with = "train_majority"
        elif predictor_kind == "hidden":
            if features is None:
                raise ValueError("Hidden predictor requires features")
            model = _fit_hidden_classifier(features[train_global], y_train, seed)
            y_pred = model.predict(features[test_global])
            coded_with = "hidden_ridge"
        elif predictor_kind == "metadata":
            if rows is None or metadata_feature is None or target is None:
                raise ValueError("Metadata predictor requires rows, feature, and target")
            y_pred = _metadata_majority_predict(
                rows,
                train_global,
                test_global,
                metadata_feature,
                target,
            )
            coded_with = f"metadata_majority:{metadata_feature}"
        else:
            raise ValueError(f"Unknown predictor kind: {predictor_kind}")

        bits = mistake_codelength_bits(y_test, y_pred, classes, epsilon)
        accuracy = float(accuracy_score(y_test, y_pred))
        balanced = safe_balanced_accuracy(y_test, y_pred)
        total_bits += bits
        total_uniform_bits += uniform_bits
        total_eval += len(y_test)
        weighted_accuracy += accuracy * len(y_test)
        weighted_balanced_accuracy += balanced * len(y_test)
        blocks.append(
            {
                "block": int(block_id),
                "train_n": int(len(train_global)),
                "test_n": int(len(test_global)),
                "coded_with": coded_with,
                "bits": float(bits),
                "uniform_bits": float(uniform_bits),
                "accuracy": accuracy,
                "balanced_accuracy": balanced,
            }
        )

    compression = clamp01(1.0 - total_bits / max(1e-12, total_uniform_bits))
    return {
        "n": int(total_eval),
        "class_count": int(class_count),
        "classes": classes[:100],
        "bits": float(total_bits),
        "uniform_bits": float(total_uniform_bits),
        "bits_per_example": float(total_bits / max(1, total_eval)),
        "uniform_bits_per_example": float(total_uniform_bits / max(1, total_eval)),
        "compression_score": float(compression),
        "accuracy": float(weighted_accuracy / max(1, total_eval - len(first_labels))),
        "balanced_accuracy": float(weighted_balanced_accuracy / max(1, total_eval - len(first_labels))),
        "blocks": blocks,
    }


def labels_for_index_subset(
    labels: np.ndarray,
    valid_indices: np.ndarray,
    subset_global_indices: np.ndarray,
) -> np.ndarray:
    label_map = {int(index): label for index, label in zip(valid_indices, labels)}
    return np.array([str(label_map[int(index)]) for index in subset_global_indices])


def score_model_confounds(
    label: str,
    activation_path: Path,
    metadata_path: Path,
    benchmark: str,
    target: str,
    confounds: Sequence[str],
    layers: Sequence[int],
    seed: int,
    epsilon: float,
) -> Dict[str, Any]:
    rows = read_jsonl(metadata_path)
    add_length_buckets(rows)
    arrays = np.load(activation_path)
    activations = arrays["activations"].astype(np.float32)
    available_layers = [int(item) for item in arrays["layers"].tolist()]
    if activations.shape[0] != len(rows):
        raise ValueError(
            f"{label}: activations rows {activations.shape[0]} do not match metadata {len(rows)}"
        )

    confound_rows: List[Dict[str, Any]] = []
    for confound in confounds:
        if confound not in rows[0]:
            continue
        confound_labels = labels_for(rows, np.arange(len(rows), dtype=np.int64), confound)
        target_labels = labels_for(rows, np.arange(len(rows), dtype=np.int64), target)
        metadata_score = prequential_codelength(
            labels=target_labels,
            predictor_kind="metadata",
            rows=rows,
            metadata_feature=confound,
            target=target,
            seed=seed,
            epsilon=epsilon,
        )
        hidden_scores = []
        for layer in layers:
            if layer not in available_layers:
                continue
            layer_pos = available_layers.index(layer)
            hidden_score = prequential_codelength(
                labels=confound_labels,
                predictor_kind="hidden",
                features=activations[:, layer_pos, :],
                seed=seed,
                epsilon=epsilon,
            )
            hidden_score["layer"] = int(layer)
            hidden_scores.append(hidden_score)
        if not hidden_scores:
            continue
        best_hidden = max(hidden_scores, key=lambda item: item["compression_score"])
        risk = 0.5 * float(best_hidden["compression_score"]) + 0.5 * float(
            metadata_score["compression_score"]
        )
        confound_rows.append(
            {
                "confound": confound,
                "risk_score": float(risk),
                "hidden_compression_score": float(best_hidden["compression_score"]),
                "target_association_compression_score": float(
                    metadata_score["compression_score"]
                ),
                "best_hidden_layer": int(best_hidden["layer"]),
                "best_hidden_bits_per_example": float(best_hidden["bits_per_example"]),
                "metadata_bits_per_example": float(metadata_score["bits_per_example"]),
                "hidden_scores": hidden_scores,
                "metadata_score": metadata_score,
            }
        )

    confound_rows.sort(key=lambda item: item["risk_score"], reverse=True)
    for rank, row in enumerate(confound_rows, start=1):
        row["rank"] = int(rank)
    return {
        "label": label,
        "benchmark": benchmark,
        "activation": str(activation_path),
        "metadata": str(metadata_path),
        "num_rows": int(len(rows)),
        "activation_shape": list(activations.shape),
        "available_layers": available_layers,
        "requested_layers": list(layers),
        "ranked_confounds": confound_rows,
    }


def aggregate_rankings(model_summaries: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: MutableMapping[str, List[Tuple[str, Mapping[str, Any]]]] = defaultdict(list)
    for summary in model_summaries:
        label = str(summary["label"])
        for row in summary["ranked_confounds"]:
            grouped[str(row["confound"])].append((label, row))
    aggregate = []
    for confound, items in grouped.items():
        risks = [float(row["risk_score"]) for _, row in items]
        hidden = [float(row["hidden_compression_score"]) for _, row in items]
        assoc = [float(row["target_association_compression_score"]) for _, row in items]
        aggregate.append(
            {
                "confound": confound,
                "mean_risk_score": float(np.mean(risks)),
                "max_risk_score": float(np.max(risks)),
                "mean_hidden_compression_score": float(np.mean(hidden)),
                "mean_target_association_compression_score": float(np.mean(assoc)),
                "num_models": int(len(items)),
                "model_scores": {label: float(row["risk_score"]) for label, row in sorted(items)},
            }
        )
    aggregate.sort(key=lambda item: item["mean_risk_score"], reverse=True)
    for rank, row in enumerate(aggregate, start=1):
        row["rank"] = int(rank)
    return aggregate


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# MDL-Style Confound Ranking",
        "",
        f"- Benchmark: {result['benchmark']}",
        f"- Target: `{result['target']}`",
        f"- Layers: {result['layers']}",
        f"- Epsilon: {result['epsilon']}",
        "",
        "This is a prequential-style mistake codelength diagnostic. Lower codelength than a uniform code yields higher compression. It is a ranking/triage signal, not a proof of hidden-confound discovery.",
        "",
        "## Aggregate Ranking",
        "",
        "| rank | confound | mean risk | max risk | hidden compression | target association compression | models |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["aggregate_ranking"]:
        lines.append(
            "| {rank} | {confound} | {mean_risk_score:.3f} | {max_risk_score:.3f} | "
            "{mean_hidden_compression_score:.3f} | "
            "{mean_target_association_compression_score:.3f} | {num_models} |".format(**row)
        )
    for summary in result["models"]:
        lines.extend(
            [
                "",
                f"## {summary['label']}",
                "",
                "| rank | confound | risk | hidden comp | metadata comp | best layer | hidden bits/ex | metadata bits/ex |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in summary["ranked_confounds"]:
            lines.append(
                "| {rank} | {confound} | {risk_score:.3f} | {hidden_compression_score:.3f} | "
                "{target_association_compression_score:.3f} | {best_hidden_layer} | "
                "{best_hidden_bits_per_example:.3f} | {metadata_bits_per_example:.3f} |".format(**row)
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_mdl_confounds(
    activation_paths: Sequence[Tuple[str, Path]],
    metadata_paths: Sequence[Tuple[str, Path]],
    benchmark: str,
    target: str,
    confounds: Sequence[str],
    layers: Sequence[int],
    output_json: Path,
    report_markdown: Optional[Path] = None,
    seed: int = 13,
    epsilon: float = 0.01,
) -> Dict[str, Any]:
    metadata_by_label = {label: path for label, path in metadata_paths}
    if not activation_paths:
        raise ValueError("At least one activation path is required")
    model_summaries = []
    for label, activation_path in activation_paths:
        if label not in metadata_by_label:
            raise ValueError(f"Missing metadata path for label {label!r}")
        model_summaries.append(
            score_model_confounds(
                label=label,
                activation_path=activation_path,
                metadata_path=metadata_by_label[label],
                benchmark=benchmark,
                target=target,
                confounds=confounds,
                layers=layers,
                seed=seed,
                epsilon=epsilon,
            )
        )
    result = {
        "benchmark": benchmark,
        "target": target,
        "confounds": list(confounds),
        "layers": [int(layer) for layer in layers],
        "seed": int(seed),
        "epsilon": float(epsilon),
        "models": model_summaries,
        "aggregate_ranking": aggregate_rankings(model_summaries),
    }
    write_json(result, output_json)
    if report_markdown is not None:
        write_markdown_report(result, report_markdown)
    return result


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activation", action="append", required=True, help="LABEL=path/to.npz")
    parser.add_argument("--metadata", action="append", required=True, help="LABEL=path/to.metadata.jsonl")
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--target", default="target_label")
    parser.add_argument("--confounds", required=True)
    parser.add_argument("--layers", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report-md")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--epsilon", type=float, default=0.01)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = run_mdl_confounds(
        activation_paths=[parse_labeled_path(item) for item in args.activation],
        metadata_paths=[parse_labeled_path(item) for item in args.metadata],
        benchmark=args.benchmark,
        target=args.target,
        confounds=parse_csv(args.confounds),
        layers=parse_int_csv(args.layers),
        output_json=Path(args.output),
        report_markdown=Path(args.report_md) if args.report_md else None,
        seed=args.seed,
        epsilon=args.epsilon,
    )
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
