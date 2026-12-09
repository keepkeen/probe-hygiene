"""Repeated shuffle and classifier robustness controls for cached probe activations."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from probe_hygiene.probe import (
    add_length_buckets,
    fit_linear_probe,
    labels_for,
    read_jsonl,
    score_predictions,
    split_indices,
    valid_split,
)


class DifferenceOfMeansClassifier(ClassifierMixin, BaseEstimator):
    """Binary nearest-centroid hyperplane expressed as a decision function."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> DifferenceOfMeansClassifier:
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("Difference-of-means requires exactly two classes")
        left = np.asarray(x[y == self.classes_[0]], dtype=np.float64).mean(axis=0)
        right = np.asarray(x[y == self.classes_[1]], dtype=np.float64).mean(axis=0)
        self.coef_ = (right - left).reshape(1, -1)
        self.intercept_ = np.asarray([-0.5 * np.dot(left + right, right - left)])
        return self

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x) @ self.coef_[0] + self.intercept_[0]

    def predict(self, x: np.ndarray) -> np.ndarray:
        scores = self.decision_function(x)
        return np.where(scores > 0.0, self.classes_[1], self.classes_[0])


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def parse_csv(value: str) -> List[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_int_csv(value: str) -> List[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_float_csv(value: str) -> List[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def classifier_configs(
    *,
    ridge_alphas: Sequence[float],
    logistic_cs: Sequence[float],
    linearsvc_cs: Sequence[float],
) -> List[Dict[str, Any]]:
    configs: List[Dict[str, Any]] = []
    for alpha in ridge_alphas:
        configs.append({"classifier": "ridge", "alpha": float(alpha)})
    for c_value in logistic_cs:
        configs.append({"classifier": "logistic", "C": float(c_value)})
    for c_value in linearsvc_cs:
        configs.append({"classifier": "linearsvc", "C": float(c_value)})
    return configs


def build_classifier(config: Mapping[str, Any], seed: int) -> Any:
    classifier = str(config["classifier"])
    if classifier == "ridge":
        estimator = RidgeClassifier(
            alpha=float(config.get("alpha", 1.0)),
            class_weight="balanced",
        )
    elif classifier == "logistic":
        estimator = LogisticRegression(
            C=float(config.get("C", 1.0)),
            class_weight="balanced",
            max_iter=5000,
            random_state=seed,
        )
    elif classifier == "linearsvc":
        estimator = LinearSVC(
            C=float(config.get("C", 1.0)),
            class_weight="balanced",
            max_iter=5000,
            random_state=seed,
            dual="auto",
        )
    elif classifier == "difference_of_means":
        estimator = DifferenceOfMeansClassifier()
    elif classifier == "lda":
        estimator = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    else:
        raise ValueError(f"Unknown classifier: {classifier}")
    return make_pipeline(StandardScaler(), estimator)


def fit_configured_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    config: Mapping[str, Any],
    seed: int,
) -> Dict[str, Any]:
    model = build_classifier(config, seed)
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    counts = Counter(str(item) for item in y_pred.tolist())
    metrics = score_predictions(y_test, y_pred)
    return {
        **metrics,
        "predicted_counts": dict(counts),
        "predicted_majority_class": counts.most_common(1)[0][0] if counts else None,
        "predicted_majority_rate": (
            float(counts.most_common(1)[0][1] / len(y_pred)) if len(y_pred) else None
        ),
    }


def quantiles(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"q025": None, "q500": None, "q975": None}
    q025, q500, q975 = np.quantile(np.array(values, dtype=np.float64), [0.025, 0.5, 0.975])
    return {"q025": float(q025), "q500": float(q500), "q975": float(q975)}


def build_robustness_controls(
    *,
    activations_path: Path,
    metadata_path: Path,
    layers: Sequence[int],
    splits: Sequence[str],
    shuffle_count: int,
    shuffle_seed: int,
    ridge_alphas: Sequence[float],
    logistic_cs: Sequence[float],
    linearsvc_cs: Sequence[float],
    seed: int,
    target: str = "target_label",
) -> Dict[str, Any]:
    arrays = np.load(activations_path)
    activations = arrays["activations"].astype(np.float32)
    available_layers = [int(item) for item in arrays["layers"].tolist()]
    layer_positions = {layer: position for position, layer in enumerate(available_layers)}
    missing_layers = [layer for layer in layers if layer not in layer_positions]
    if missing_layers:
        raise ValueError(f"Requested layers are missing from activations: {missing_layers}")
    rows = read_jsonl(metadata_path)
    add_length_buckets(rows)

    shuffle_rows: List[Dict[str, Any]] = []
    classifier_rows: List[Dict[str, Any]] = []
    configs = classifier_configs(
        ridge_alphas=ridge_alphas,
        logistic_cs=logistic_cs,
        linearsvc_cs=linearsvc_cs,
    )
    for split in splits:
        split_pair = split_indices(rows, target, split, seed)
        if split_pair is None:
            continue
        train_indices, test_indices = split_pair
        if not valid_split(rows, train_indices, test_indices, target):
            continue
        y_train = labels_for(rows, train_indices, target)
        y_test = labels_for(rows, test_indices, target)
        for layer in layers:
            layer_pos = layer_positions[layer]
            x_train = activations[train_indices, layer_pos, :]
            x_test = activations[test_indices, layer_pos, :]
            target_metrics = fit_linear_probe(
                x_train,
                y_train,
                x_test,
                y_test,
                seed=seed,
                classifier="ridge",
            )
            shuffle_accuracies: List[float] = []
            shuffle_balanced: List[float] = []
            for offset in range(shuffle_count):
                rng = np.random.default_rng(shuffle_seed + offset)
                shuffled_y_train = rng.permutation(y_train)
                metrics = fit_linear_probe(
                    x_train,
                    shuffled_y_train,
                    x_test,
                    y_test,
                    seed=seed + offset,
                    classifier="ridge",
                )
                shuffle_accuracies.append(float(metrics["accuracy"]))
                shuffle_balanced.append(float(metrics["balanced_accuracy"]))
            shuffle_summary = {
                "split": split,
                "layer": int(layer),
                "target_accuracy": float(target_metrics["accuracy"]),
                "target_balanced_accuracy": float(target_metrics["balanced_accuracy"]),
                "shuffle_count": int(shuffle_count),
                "shuffle_accuracy_mean": float(np.mean(shuffle_accuracies))
                if shuffle_accuracies
                else None,
                "shuffle_accuracy_std": float(np.std(shuffle_accuracies))
                if shuffle_accuracies
                else None,
                "shuffle_balanced_accuracy_mean": (
                    float(np.mean(shuffle_balanced)) if shuffle_balanced else None
                ),
                "shuffle_balanced_accuracy_std": (
                    float(np.std(shuffle_balanced)) if shuffle_balanced else None
                ),
                "shuffle_accuracy_quantiles": quantiles(shuffle_accuracies),
                "target_accuracy_percentile_vs_shuffle": (
                    float(
                        np.mean(np.array(shuffle_accuracies) <= float(target_metrics["accuracy"]))
                    )
                    if shuffle_accuracies
                    else None
                ),
            }
            shuffle_rows.append(shuffle_summary)
            for config in configs:
                metrics = fit_configured_classifier(
                    x_train,
                    y_train,
                    x_test,
                    y_test,
                    config=config,
                    seed=seed,
                )
                classifier_rows.append(
                    {
                        "split": split,
                        "layer": int(layer),
                        "config": dict(config),
                        **metrics,
                    }
                )
    return {
        "activations": str(activations_path),
        "metadata": str(metadata_path),
        "available_layers": available_layers,
        "layers": [int(item) for item in layers],
        "splits": list(splits),
        "target": target,
        "shuffle_count": int(shuffle_count),
        "shuffle_seed": int(shuffle_seed),
        "seed": int(seed),
        "classifier_configs": configs,
        "repeated_shuffle": shuffle_rows,
        "classifier_robustness": classifier_rows,
    }


def fmt_number(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Robustness Controls",
        "",
        f"- Activations: `{result.get('activations')}`",
        f"- Metadata: `{result.get('metadata')}`",
        f"- Layers: {result.get('layers')}",
        f"- Splits: {result.get('splits')}",
        "",
        "## Repeated Label-Shuffle Controls",
        "",
        "| split | layer | target acc | shuffle mean | shuffle std | shuffle 95% | target percentile |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for row in result.get("repeated_shuffle", []):
        quantile = row.get("shuffle_accuracy_quantiles") or {}
        interval = f"[{fmt_number(quantile.get('q025'))}, {fmt_number(quantile.get('q975'))}]"
        lines.append(
            "| {split} | {layer} | {target} | {mean} | {std} | {interval} | {pct} |".format(
                split=row["split"],
                layer=row["layer"],
                target=fmt_number(row.get("target_accuracy")),
                mean=fmt_number(row.get("shuffle_accuracy_mean")),
                std=fmt_number(row.get("shuffle_accuracy_std")),
                interval=interval,
                pct=fmt_number(row.get("target_accuracy_percentile_vs_shuffle")),
            )
        )
    lines.extend(
        [
            "",
            "## Classifier And Regularization Robustness",
            "",
            "| split | layer | classifier | param | acc | bal acc | majority prediction |",
            "| --- | ---: | --- | --- | ---: | ---: | --- |",
        ]
    )
    for row in result.get("classifier_robustness", []):
        config = row["config"]
        if config["classifier"] == "ridge":
            param = f"alpha={config.get('alpha')}"
        else:
            param = f"C={config.get('C')}"
        majority = row.get("predicted_majority_class")
        majority_text = (
            f"{majority} ({fmt_number(row.get('predicted_majority_rate'))})"
            if majority is not None
            else "n/a"
        )
        lines.append(
            "| {split} | {layer} | {classifier} | {param} | {acc} | {bal} | {majority} |".format(
                split=row["split"],
                layer=row["layer"],
                classifier=config["classifier"],
                param=param,
                acc=fmt_number(row.get("accuracy")),
                bal=fmt_number(row.get("balanced_accuracy")),
                majority=majority_text,
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activations", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report-md")
    parser.add_argument("--layers", required=True)
    parser.add_argument("--splits", default="counterfactual")
    parser.add_argument("--shuffle-count", type=int, default=50)
    parser.add_argument("--shuffle-seed", type=int, default=101)
    parser.add_argument("--ridge-alphas", default="0.1,1,10,100,1000")
    parser.add_argument("--logistic-cs", default="0.01,0.1,1")
    parser.add_argument("--linearsvc-cs", default="0.01,0.1,1")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--target", default="target_label")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_robustness_controls(
        activations_path=Path(args.activations),
        metadata_path=Path(args.metadata),
        layers=parse_int_csv(args.layers),
        splits=parse_csv(args.splits),
        shuffle_count=args.shuffle_count,
        shuffle_seed=args.shuffle_seed,
        ridge_alphas=parse_float_csv(args.ridge_alphas),
        logistic_cs=parse_float_csv(args.logistic_cs),
        linearsvc_cs=parse_float_csv(args.linearsvc_cs),
        seed=args.seed,
        target=args.target,
    )
    write_json(result, Path(args.output))
    if args.report_md:
        write_markdown_report(result, Path(args.report_md))
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
