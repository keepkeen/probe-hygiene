"""Nested claim-text plus selected-activation FEVER score stacker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from probe_hygiene.fever_nested_selection import (
    aggregate_metrics,
    bootstrap_mean_ci_chunked,
    foldwise_discriminative_metrics,
    write_json,
    write_jsonl,
)
from probe_hygiene.prediction_significance import exact_two_sided_sign_p
from probe_hygiene.probe import labels_for, read_jsonl
from probe_hygiene.robustness_controls import build_classifier
from probe_hygiene.threshold_margin_audit import decision_scores
from probe_hygiene.validated_config_audit import indices_for_template_folds


def resolve_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def selected_configs(
    nested_result: Mapping[str, Any],
    *,
    model_id: str,
) -> Dict[Tuple[int, str], Mapping[str, Any]]:
    selected: Dict[Tuple[int, str], Mapping[str, Any]] = {}
    model = next(item for item in nested_result["models"] if str(item["model_id"]) == model_id)
    for row in model["selections"]:
        if str(row["run_id"]) != "nested":
            continue
        key = (int(row["outer_test_fold"]), str(row["selection_protocol"]))
        if key in selected:
            raise ValueError(f"Duplicate nested selection {model_id} {key}")
        selected[key] = row
    expected = {
        (fold, protocol) for fold in range(5) for protocol in ["id_selected", "mixed_selected"]
    }
    if set(selected) != expected:
        raise ValueError(f"Incomplete nested selections for {model_id}")
    return selected


def text_for_indices(
    rows: Sequence[Mapping[str, Any]],
    indices: np.ndarray,
) -> List[str]:
    return [str(rows[int(index)]["claim"]) for index in indices]


def train_text_model(y_train: np.ndarray, seed: int) -> LogisticRegression:
    return LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        random_state=seed,
    )


def text_positive_scores(
    model: LogisticRegression,
    x_eval: Any,
    *,
    positive_label: str,
) -> np.ndarray:
    classes = [str(item) for item in model.classes_]
    return np.asarray(model.predict_proba(x_eval)[:, classes.index(positive_label)])


def sentence_embedding_indices(
    *,
    rows: Sequence[Mapping[str, Any]],
    indices: np.ndarray,
    embedding_index_by_semantic_id: Mapping[str, int],
) -> np.ndarray:
    return np.asarray(
        [embedding_index_by_semantic_id[str(rows[int(index)]["semantic_id"])] for index in indices],
        dtype=np.int64,
    )


def prediction_rows(
    *,
    model_id: str,
    split_id: str,
    protocol: str,
    method: str,
    template: str,
    test_fold: int,
    indices: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    predictions: np.ndarray,
    scores: np.ndarray,
) -> List[Dict[str, Any]]:
    output = []
    for index, prediction, score in zip(indices, predictions, scores):
        row = rows[int(index)]
        truth = str(row["target_label"])
        output.append(
            {
                "model_id": model_id,
                "run_id": split_id,
                "selection_protocol": f"{protocol}:{method}",
                "base_selection_protocol": protocol,
                "baseline_method": method,
                "outer_test_fold": test_fold,
                "eval_template": template,
                "semantic_id": str(row["semantic_id"]),
                "example_id": str(row["example_id"]),
                "y_true": truth,
                "y_pred": str(prediction),
                "score": float(score),
                "correct": truth == str(prediction),
            }
        )
    return output


def incremental_comparisons(
    predictions: Sequence[Mapping[str, Any]],
    *,
    positive_label: str,
    bootstrap_samples: int,
    seed: int,
) -> List[Dict[str, Any]]:
    pairs = [
        ("tfidf_claim", "tfidf_activation_stacker"),
        ("e5_claim", "e5_activation_stacker"),
    ]
    groups = sorted(
        {
            (
                str(row["model_id"]),
                str(row["base_selection_protocol"]),
                str(row["eval_template"]),
            )
            for row in predictions
        }
    )
    output: List[Dict[str, Any]] = []
    for model_id, protocol, template in groups:
        method_rows: Dict[str, Dict[str, Mapping[str, Any]]] = {}
        for row in predictions:
            if (
                str(row["model_id"]) == model_id
                and str(row["base_selection_protocol"]) == protocol
                and str(row["eval_template"]) == template
            ):
                method_rows.setdefault(str(row["baseline_method"]), {})[
                    str(row["semantic_id"])
                ] = row
        for base_method, combined_method in pairs:
            if base_method not in method_rows or combined_method not in method_rows:
                continue
            base = method_rows[base_method]
            combined = method_rows[combined_method]
            semantic_ids = sorted(set(base).intersection(combined))
            if len(semantic_ids) != len(base) or len(semantic_ids) != len(combined):
                raise ValueError("Incremental comparison prediction coverage mismatch")
            y_true = np.asarray([str(base[item]["y_true"]) for item in semantic_ids])
            if any(
                str(combined[item]["y_true"]) != truth
                for item, truth in zip(semantic_ids, y_true)
            ):
                raise ValueError("Incremental comparison target mismatch")
            outer_folds = np.asarray(
                [int(base[item]["outer_test_fold"]) for item in semantic_ids],
                dtype=np.int64,
            )
            if any(
                int(combined[item]["outer_test_fold"]) != fold
                for item, fold in zip(semantic_ids, outer_folds)
            ):
                raise ValueError("Incremental comparison fold mismatch")
            base_correct = np.asarray(
                [bool(base[item]["correct"]) for item in semantic_ids], dtype=bool
            )
            combined_correct = np.asarray(
                [bool(combined[item]["correct"]) for item in semantic_ids], dtype=bool
            )
            accuracy_delta = combined_correct.astype(np.float64) - base_correct.astype(
                np.float64
            )
            base_scores = np.asarray(
                [float(base[item]["score"]) for item in semantic_ids], dtype=np.float64
            )
            combined_scores = np.asarray(
                [float(combined[item]["score"]) for item in semantic_ids], dtype=np.float64
            )
            base_ranking = foldwise_discriminative_metrics(
                y_true=y_true,
                scores=base_scores,
                outer_folds=outer_folds,
                positive_label=positive_label,
            )
            combined_ranking = foldwise_discriminative_metrics(
                y_true=y_true,
                scores=combined_scores,
                outer_folds=outer_folds,
                positive_label=positive_label,
            )
            rng = np.random.default_rng(seed + len(output))
            auc_deltas = np.empty(bootstrap_samples, dtype=np.float64)
            fold_indices = {
                fold: np.flatnonzero(outer_folds == fold)
                for fold in sorted(set(outer_folds.tolist()))
            }
            for sample in range(bootstrap_samples):
                draw = np.concatenate(
                    [
                        rng.choice(indices, size=len(indices), replace=True)
                        for indices in fold_indices.values()
                    ]
                )
                base_draw = foldwise_discriminative_metrics(
                    y_true=y_true[draw],
                    scores=base_scores[draw],
                    outer_folds=outer_folds[draw],
                    positive_label=positive_label,
                )["auroc"]
                combined_draw = foldwise_discriminative_metrics(
                    y_true=y_true[draw],
                    scores=combined_scores[draw],
                    outer_folds=outer_folds[draw],
                    positive_label=positive_label,
                )["auroc"]
                auc_deltas[sample] = (
                    float(combined_draw) - float(base_draw)
                    if base_draw is not None and combined_draw is not None
                    else np.nan
                )
            finite_auc_deltas = auc_deltas[np.isfinite(auc_deltas)]
            if len(finite_auc_deltas) != bootstrap_samples:
                raise ValueError("A bootstrap draw lost both classes within an outer fold")
            base_only = int(np.sum(base_correct & ~combined_correct))
            combined_only = int(np.sum(~base_correct & combined_correct))
            output.append(
                {
                    "model_id": model_id,
                    "base_selection_protocol": protocol,
                    "eval_template": template,
                    "base_method": base_method,
                    "combined_method": combined_method,
                    "paired_n": len(semantic_ids),
                    "accuracy_delta": float(np.mean(accuracy_delta)),
                    "accuracy_delta_bootstrap_95": bootstrap_mean_ci_chunked(
                        accuracy_delta,
                        samples=bootstrap_samples,
                        seed=seed + 10_000 + len(output),
                    ),
                    "base_only_correct": base_only,
                    "combined_only_correct": combined_only,
                    "paired_exact_sign_p": exact_two_sided_sign_p(
                        base_only, combined_only
                    ),
                    "base_auroc": base_ranking["auroc"],
                    "combined_auroc": combined_ranking["auroc"],
                    "auroc_delta": float(combined_ranking["auroc"])
                    - float(base_ranking["auroc"]),
                    "auroc_delta_outer_fold_bootstrap_95": [
                        float(item)
                        for item in np.quantile(finite_auc_deltas, [0.025, 0.975])
                    ],
                    "bootstrap_samples": bootstrap_samples,
                }
            )
    return output


def build_model_stacker(
    *,
    model_spec: Mapping[str, Any],
    nested_result: Mapping[str, Any],
    base_dir: Path,
    metadata_path: Path,
    split_id: str,
    templates: Sequence[str],
    train_template: str,
    target: str,
    positive_label: str,
    seed: int,
    tfidf_max_features: int,
    sentence_embeddings_path: Optional[Path],
    sentence_metadata_path: Optional[Path],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    model_id = str(model_spec["model_id"])
    arrays = np.load(resolve_path(base_dir, str(model_spec["activations"])))
    activations = arrays["activations"].astype(np.float32)
    layers = [int(item) for item in arrays["layers"].tolist()]
    layer_positions = {layer: index for index, layer in enumerate(layers)}
    rows = read_jsonl(metadata_path)
    if len(rows) != activations.shape[0]:
        raise ValueError("Stacker metadata/activation alignment mismatch")
    selections = selected_configs(nested_result, model_id=model_id)
    sentence_embeddings: Optional[np.ndarray] = None
    embedding_index_by_semantic_id: Dict[str, int] = {}
    if sentence_embeddings_path is not None:
        if sentence_metadata_path is None:
            raise ValueError("Sentence metadata is required with sentence embeddings")
        sentence_embeddings = np.load(sentence_embeddings_path, mmap_mode="r")
        sentence_rows = read_jsonl(sentence_metadata_path)
        if sentence_embeddings.ndim != 2 or len(sentence_rows) != sentence_embeddings.shape[0]:
            raise ValueError("Sentence embedding/metadata alignment mismatch")
        for index, sentence_row in enumerate(sentence_rows):
            semantic_id = str(sentence_row["semantic_id"])
            if semantic_id in embedding_index_by_semantic_id:
                raise ValueError(f"Duplicate sentence embedding semantic_id: {semantic_id}")
            embedding_index_by_semantic_id[semantic_id] = index
        missing = {str(row["semantic_id"]) for row in rows} - set(embedding_index_by_semantic_id)
        if missing:
            raise ValueError(f"Missing sentence embeddings for {len(missing)} semantic ids")
    all_predictions: List[Dict[str, Any]] = []
    fold_records: List[Dict[str, Any]] = []

    for test_fold in range(5):
        selection_example = selections[(test_fold, "id_selected")]
        validation_fold = int(selection_example["inner_validation_fold"])
        train_folds = [int(item) for item in selection_example["inner_train_folds"]]
        train_indices = indices_for_template_folds(
            rows,
            template_id=train_template,
            folds=train_folds,
        )
        validation_indices = indices_for_template_folds(
            rows,
            template_id=train_template,
            folds=[validation_fold],
        )
        y_train = labels_for(rows, train_indices, target)
        y_validation = labels_for(rows, validation_indices, target)

        vectorizer = TfidfVectorizer(
            max_features=tfidf_max_features,
            ngram_range=(1, 2),
        )
        x_text_train = vectorizer.fit_transform(text_for_indices(rows, train_indices))
        text_model = train_text_model(y_train, seed + test_fold)
        text_model.fit(x_text_train, y_train)
        text_validation = vectorizer.transform(text_for_indices(rows, validation_indices))
        text_validation_scores = text_positive_scores(
            text_model,
            text_validation,
            positive_label=positive_label,
        )
        sentence_model: Optional[LogisticRegression] = None
        sentence_validation_scores: Optional[np.ndarray] = None
        if sentence_embeddings is not None:
            sentence_train_indices = sentence_embedding_indices(
                rows=rows,
                indices=train_indices,
                embedding_index_by_semantic_id=embedding_index_by_semantic_id,
            )
            sentence_validation_indices = sentence_embedding_indices(
                rows=rows,
                indices=validation_indices,
                embedding_index_by_semantic_id=embedding_index_by_semantic_id,
            )
            sentence_model = train_text_model(y_train, seed + 1000 + test_fold)
            sentence_model.fit(sentence_embeddings[sentence_train_indices], y_train)
            sentence_validation_scores = text_positive_scores(
                sentence_model,
                sentence_embeddings[sentence_validation_indices],
                positive_label=positive_label,
            )

        for protocol in ["id_selected", "mixed_selected"]:
            selection = selections[(test_fold, protocol)]
            layer = int(selection["layer"])
            activation_model = build_classifier(selection["config"], seed + test_fold)
            activation_model.fit(
                activations[train_indices, layer_positions[layer], :],
                y_train,
            )
            activation_validation_scores = decision_scores(
                activation_model,
                activations[validation_indices, layer_positions[layer], :],
                positive_label,
            )
            stacker_train = np.column_stack([activation_validation_scores, text_validation_scores])
            stacker = build_classifier(
                {"classifier": "logistic", "C": 1.0},
                seed + 100 + test_fold,
            )
            stacker.fit(stacker_train, y_validation)
            sentence_stacker = None
            if sentence_validation_scores is not None:
                sentence_stacker_train = np.column_stack(
                    [activation_validation_scores, sentence_validation_scores]
                )
                sentence_stacker = build_classifier(
                    {"classifier": "logistic", "C": 1.0},
                    seed + 200 + test_fold,
                )
                sentence_stacker.fit(sentence_stacker_train, y_validation)
            fold_records.append(
                {
                    "model_id": model_id,
                    "split_id": split_id,
                    "outer_test_fold": test_fold,
                    "inner_validation_fold": validation_fold,
                    "inner_train_folds": train_folds,
                    "selection_protocol": protocol,
                    "layer": layer,
                    "config": dict(selection["config"]),
                    "tfidf_vocabulary_size": len(vectorizer.vocabulary_),
                }
            )
            for template in templates:
                indices = indices_for_template_folds(
                    rows,
                    template_id=template,
                    folds=[test_fold],
                )
                x_activation = activations[indices, layer_positions[layer], :]
                activation_predictions = np.asarray(activation_model.predict(x_activation))
                activation_scores = decision_scores(
                    activation_model,
                    x_activation,
                    positive_label,
                )
                x_text = vectorizer.transform(text_for_indices(rows, indices))
                text_predictions = np.asarray(text_model.predict(x_text))
                text_scores = text_positive_scores(
                    text_model,
                    x_text,
                    positive_label=positive_label,
                )
                x_stacker = np.column_stack([activation_scores, text_scores])
                stacked_predictions = np.asarray(stacker.predict(x_stacker))
                stacked_scores = decision_scores(stacker, x_stacker, positive_label)
                methods = [
                    ("activation_only", activation_predictions, activation_scores),
                    ("tfidf_claim", text_predictions, text_scores),
                    ("tfidf_activation_stacker", stacked_predictions, stacked_scores),
                ]
                if sentence_embeddings is not None:
                    if sentence_model is None or sentence_stacker is None:
                        raise RuntimeError("Sentence stacker was not initialized")
                    sentence_indices = sentence_embedding_indices(
                        rows=rows,
                        indices=indices,
                        embedding_index_by_semantic_id=embedding_index_by_semantic_id,
                    )
                    sentence_values = sentence_embeddings[sentence_indices]
                    sentence_predictions = np.asarray(sentence_model.predict(sentence_values))
                    sentence_scores = text_positive_scores(
                        sentence_model,
                        sentence_values,
                        positive_label=positive_label,
                    )
                    sentence_stacked_values = np.column_stack([activation_scores, sentence_scores])
                    sentence_stacked_predictions = np.asarray(
                        sentence_stacker.predict(sentence_stacked_values)
                    )
                    sentence_stacked_scores = decision_scores(
                        sentence_stacker,
                        sentence_stacked_values,
                        positive_label,
                    )
                    methods.extend(
                        [
                            ("e5_claim", sentence_predictions, sentence_scores),
                            (
                                "e5_activation_stacker",
                                sentence_stacked_predictions,
                                sentence_stacked_scores,
                            ),
                        ]
                    )
                for method, method_predictions, method_scores in methods:
                    all_predictions.extend(
                        prediction_rows(
                            model_id=model_id,
                            split_id=split_id,
                            protocol=protocol,
                            method=method,
                            template=template,
                            test_fold=test_fold,
                            indices=indices,
                            rows=rows,
                            predictions=method_predictions,
                            scores=method_scores,
                        )
                    )
    return (
        {
            "model_id": model_id,
            "split_id": split_id,
            "activations": str(model_spec["activations"]),
            "metadata": str(metadata_path),
            "fold_records": fold_records,
        },
        all_predictions,
    )


def build_score_stacker_audit(
    *,
    config_path: Path,
    nested_result_path: Path,
    metadata_path: Path,
    base_dir: Path,
    split_id: str,
    sentence_embeddings_path: Optional[Path] = None,
    sentence_metadata_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    nested_result = json.loads(nested_result_path.read_text(encoding="utf-8"))
    predictions: List[Dict[str, Any]] = []
    models: List[Dict[str, Any]] = []
    for model_spec in config["models"]:
        model, model_predictions = build_model_stacker(
            model_spec=model_spec,
            nested_result=nested_result,
            base_dir=base_dir,
            metadata_path=metadata_path,
            split_id=split_id,
            templates=[str(item) for item in config["templates"]],
            train_template=str(config["templates"][0]),
            target=str(config["target"]),
            positive_label=str(config["positive_label"]),
            seed=int(config["seed"]),
            tfidf_max_features=20000,
            sentence_embeddings_path=sentence_embeddings_path,
            sentence_metadata_path=sentence_metadata_path,
        )
        models.append(model)
        predictions.extend(model_predictions)
    result = {
        "protocol": "phase38_nested_validation_score_stacker_v1",
        "split_id": split_id,
        "config": str(config_path),
        "nested_result": str(nested_result_path),
        "metadata": str(metadata_path),
        "sentence_embeddings": (
            str(sentence_embeddings_path) if sentence_embeddings_path is not None else None
        ),
        "sentence_metadata": (
            str(sentence_metadata_path) if sentence_metadata_path is not None else None
        ),
        "stacker_training": (
            "base models fit on three inner-train folds; two-score stacker fit only on the "
            "inner-validation ID fold; untouched outer fold used once"
        ),
        "models": models,
        "aggregate_metrics": aggregate_metrics(
            predictions,
            positive_label=str(config["positive_label"]),
        ),
        "incremental_comparisons": incremental_comparisons(
            predictions,
            positive_label=str(config["positive_label"]),
            bootstrap_samples=int(config.get("stacker_incremental_bootstrap_samples", 5000)),
            seed=int(config["seed"]) + 30_000,
        ),
    }
    return result, predictions


def write_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 38 FEVER Claim-Text + Activation Score Stacker",
        "",
        str(result["stacker_training"]),
        "",
        "| model | base selection / method | template | acc | AUROC | AUPRC | pred+ | entropy |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["aggregate_metrics"]:
        lines.append(
            f"| {row['model_id']} | {row['selection_protocol']} | {row['eval_template']} | "
            f"{row['accuracy']:.3f} | {row['auroc']:.3f} | {row['auprc']:.3f} | "
            f"{row['positive_pred_rate']:.3f} | {row['prediction_entropy']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Incremental Paired Comparisons",
            "",
            (
                "| model | protocol | template | base -> combined | dAcc [95%] | sign p | "
                "dAUROC [95%] |"
            ),
            "| --- | --- | --- | --- | --- | ---: | --- |",
        ]
    )
    for row in result["incremental_comparisons"]:
        accuracy_ci = row["accuracy_delta_bootstrap_95"]
        auroc_ci = row["auroc_delta_outer_fold_bootstrap_95"]
        lines.append(
            f"| {row['model_id']} | {row['base_selection_protocol']} | "
            f"{row['eval_template']} | {row['base_method']} -> {row['combined_method']} | "
            f"{row['accuracy_delta']:.3f} [{accuracy_ci[0]:.3f}, {accuracy_ci[1]:.3f}] | "
            f"{row['paired_exact_sign_p']:.4f} | {row['auroc_delta']:.3f} "
            f"[{auroc_ci[0]:.3f}, {auroc_ci[1]:.3f}] |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--nested-result", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--split-id", required=True)
    parser.add_argument("--sentence-embeddings")
    parser.add_argument("--sentence-metadata")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--predictions-jsonl", required=True)
    parser.add_argument("--report-md", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result, predictions = build_score_stacker_audit(
        config_path=Path(args.config),
        nested_result_path=Path(args.nested_result),
        metadata_path=Path(args.metadata),
        base_dir=Path(args.base_dir),
        split_id=args.split_id,
        sentence_embeddings_path=(
            Path(args.sentence_embeddings) if args.sentence_embeddings else None
        ),
        sentence_metadata_path=(Path(args.sentence_metadata) if args.sentence_metadata else None),
    )
    write_json(result, Path(args.output_json))
    write_jsonl(predictions, Path(args.predictions_jsonl))
    write_report(result, Path(args.report_md))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
