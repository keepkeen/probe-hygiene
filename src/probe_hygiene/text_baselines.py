"""Metadata and lexical text baselines for FEVER-style prompt shifts."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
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

from probe_hygiene.probe import add_length_buckets, labels_for, read_jsonl

DEFAULT_METADATA_FEATURES = [
    "template_id",
    "source_family",
    "topic",
    "negation_flag",
    "prompt_length_words",
    "length_bin",
]


def parse_csv(value: str) -> List[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_int_csv(value: str) -> List[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def fold_value(row: Mapping[str, Any]) -> int:
    return int(row.get("semantic_fold", row.get("fold", -1)))


def indices_for_template_folds(
    rows: Sequence[Mapping[str, Any]],
    *,
    template: str,
    folds: Sequence[int],
) -> np.ndarray:
    fold_set = {int(item) for item in folds}
    return np.asarray(
        [
            index
            for index, row in enumerate(rows)
            if str(row.get("template_id")) == str(template) and fold_value(row) in fold_set
        ],
        dtype=np.int64,
    )


def build_splits(
    rows: Sequence[Mapping[str, Any]],
    *,
    train_template: str,
    cf_template: str,
    unseen_template: str,
    train_folds: Sequence[int],
    validation_folds: Sequence[int],
    test_folds: Sequence[int],
) -> Dict[str, np.ndarray]:
    return {
        "train": indices_for_template_folds(rows, template=train_template, folds=train_folds),
        "id_validation": indices_for_template_folds(
            rows, template=train_template, folds=validation_folds
        ),
        "cf_validation": indices_for_template_folds(
            rows, template=cf_template, folds=validation_folds
        ),
        "unseen_validation": indices_for_template_folds(
            rows, template=unseen_template, folds=validation_folds
        ),
        "id_test": indices_for_template_folds(rows, template=train_template, folds=test_folds),
        "cf_test": indices_for_template_folds(rows, template=cf_template, folds=test_folds),
        "unseen_template_test": indices_for_template_folds(
            rows, template=unseen_template, folds=test_folds
        ),
    }


def text_for_row(row: Mapping[str, Any], text_field: str) -> str:
    value = row.get(text_field)
    if value is not None:
        return str(value)
    if row.get("prompt") is not None:
        return str(row["prompt"])
    return str(row.get("claim", ""))


def derived_feature(row: Mapping[str, Any], feature: str, text_field: str) -> Optional[Any]:
    if feature in row and row.get(feature) is not None:
        return row.get(feature)
    text = text_for_row(row, text_field)
    if feature == "contains_question_mark":
        return "true" if "?" in text else "false"
    if feature == "contains_negation_word":
        lowered = text.lower()
        words = [" not ", " no ", " never ", " cannot ", " incapable ", "n't"]
        return "true" if any(word in f" {lowered} " for word in words) else "false"
    if feature == "length_bin":
        return row.get("length_bucket")
    return None


def metadata_dicts(
    rows: Sequence[Mapping[str, Any]],
    indices: np.ndarray,
    *,
    features: Sequence[str],
    text_field: str,
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    for index in indices.tolist():
        row = rows[int(index)]
        feature_row: Dict[str, Any] = {}
        for feature in features:
            value = derived_feature(row, str(feature), text_field)
            if value is None or value == "":
                continue
            if isinstance(value, bool):
                feature_row[str(feature)] = str(value).lower()
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                number = float(value)
                if not math.isnan(number):
                    feature_row[str(feature)] = number
            else:
                feature_row[str(feature)] = str(value)
        output.append(feature_row)
    return output


def texts_for_indices(
    rows: Sequence[Mapping[str, Any]],
    indices: np.ndarray,
    *,
    text_field: str,
) -> List[str]:
    return [text_for_row(rows[int(index)], text_field) for index in indices.tolist()]


def train_model(y_train: np.ndarray, seed: int) -> LogisticRegression:
    model = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        random_state=seed,
    )
    return model


def positive_scores(
    model: LogisticRegression,
    x_eval: Any,
    *,
    positive_label: str,
) -> np.ndarray:
    classes = [str(item) for item in model.classes_]
    if hasattr(model, "predict_proba") and positive_label in classes:
        return np.asarray(model.predict_proba(x_eval)[:, classes.index(positive_label)])
    raw_scores = np.asarray(model.decision_function(x_eval), dtype=np.float64)
    if raw_scores.ndim == 1:
        if len(classes) == 2 and classes[0] == positive_label:
            return -raw_scores
        return raw_scores
    if positive_label in classes:
        return raw_scores[:, classes.index(positive_label)]
    return raw_scores[:, 0]


def ece_binary(y_true: np.ndarray, probs: np.ndarray, *, bins: int = 10) -> float:
    if len(y_true) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y_true)
    error = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        if high == 1.0:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        if not np.any(mask):
            continue
        confidence = float(np.mean(probs[mask]))
        accuracy = float(np.mean(y_true[mask]))
        error += float(np.sum(mask) / total) * abs(confidence - accuracy)
    return error


def tv_distance(left_counts: Mapping[str, int], right_counts: Mapping[str, int]) -> float:
    labels = sorted(set(left_counts) | set(right_counts))
    left_total = max(sum(left_counts.values()), 1)
    right_total = max(sum(right_counts.values()), 1)
    return 0.5 * sum(
        abs(left_counts.get(label, 0) / left_total - right_counts.get(label, 0) / right_total)
        for label in labels
    )


def metric_row(
    *,
    method: str,
    split: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    train_counts: Mapping[str, int],
    positive_label: str,
) -> Dict[str, Any]:
    y_true_text = [str(item) for item in y_true.tolist()]
    y_pred_text = [str(item) for item in y_pred.tolist()]
    pred_counts = dict(Counter(y_pred_text))
    majority = Counter(y_pred_text).most_common(1)[0] if y_pred_text else (None, 0)
    binary_true = np.asarray([1 if item == positive_label else 0 for item in y_true_text])
    out = {
        "method": method,
        "split": split,
        "n": int(len(y_true_text)),
        "accuracy": float(accuracy_score(y_true_text, y_pred_text)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_text, y_pred_text)),
        "macro_f1": float(f1_score(y_true_text, y_pred_text, average="macro")),
        "true_counts": dict(Counter(y_true_text)),
        "predicted_counts": pred_counts,
        "predicted_majority_class": majority[0],
        "predicted_majority_rate": float(majority[1] / len(y_pred_text)) if y_pred_text else None,
        "prior_shift_tv_from_train": tv_distance(train_counts, pred_counts),
        "predicted_positive_rate": float(np.mean([item == positive_label for item in y_pred_text]))
        if y_pred_text
        else None,
    }
    if len(set(binary_true.tolist())) == 2:
        out["auroc"] = float(roc_auc_score(binary_true, scores))
        out["auprc"] = float(average_precision_score(binary_true, scores))
        clipped = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
        out["brier"] = float(brier_score_loss(binary_true, clipped))
        out["ece"] = ece_binary(binary_true, clipped)
    else:
        out["auroc"] = None
        out["auprc"] = None
        out["brier"] = None
        out["ece"] = None
    return out


def build_feature_matrices(
    *,
    rows: Sequence[Mapping[str, Any]],
    splits: Mapping[str, np.ndarray],
    method: str,
    metadata_features: Sequence[str],
    text_field: str,
    tfidf_max_features: int,
    seed: int,
) -> Tuple[Any, Dict[str, Any]]:
    train_indices = splits["train"]
    if method == "metadata_logistic":
        vectorizer = DictVectorizer(sparse=True)
        train_x = vectorizer.fit_transform(
            metadata_dicts(rows, train_indices, features=metadata_features, text_field=text_field)
        )
        matrices = {
            split: vectorizer.transform(
                metadata_dicts(rows, indices, features=metadata_features, text_field=text_field)
            )
            for split, indices in splits.items()
        }
        return train_x, matrices
    if method == "tfidf_logistic":
        vectorizer = TfidfVectorizer(max_features=tfidf_max_features, ngram_range=(1, 2))
        train_x = vectorizer.fit_transform(
            texts_for_indices(rows, train_indices, text_field=text_field)
        )
        matrices = {
            split: vectorizer.transform(texts_for_indices(rows, indices, text_field=text_field))
            for split, indices in splits.items()
        }
        return train_x, matrices
    if method == "metadata_plus_tfidf_logistic":
        metadata_vectorizer = DictVectorizer(sparse=True)
        text_vectorizer = TfidfVectorizer(
            max_features=tfidf_max_features,
            ngram_range=(1, 2),
        )
        metadata_train = metadata_vectorizer.fit_transform(
            metadata_dicts(rows, train_indices, features=metadata_features, text_field=text_field)
        )
        text_train = text_vectorizer.fit_transform(
            texts_for_indices(rows, train_indices, text_field=text_field)
        )
        train_x = sparse.hstack([metadata_train, text_train], format="csr")
        matrices = {}
        for split, indices in splits.items():
            metadata_x = metadata_vectorizer.transform(
                metadata_dicts(rows, indices, features=metadata_features, text_field=text_field)
            )
            text_x = text_vectorizer.transform(
                texts_for_indices(rows, indices, text_field=text_field)
            )
            matrices[split] = sparse.hstack([metadata_x, text_x], format="csr")
        return train_x, matrices
    raise ValueError(f"Unknown method: {method}")


def build_text_baselines(
    *,
    manifest: Path,
    output_json: Path,
    report_md: Optional[Path],
    train_template: str,
    cf_template: str,
    unseen_template: str,
    train_folds: Sequence[int],
    validation_folds: Sequence[int],
    test_folds: Sequence[int],
    target: str,
    positive_label: str,
    metadata_features: Sequence[str],
    tfidf_max_features: int,
    text_field: str = "prompt",
    seed: int = 13,
) -> Dict[str, Any]:
    rows = read_jsonl(manifest)
    add_length_buckets(rows)
    splits = build_splits(
        rows,
        train_template=train_template,
        cf_template=cf_template,
        unseen_template=unseen_template,
        train_folds=train_folds,
        validation_folds=validation_folds,
        test_folds=test_folds,
    )
    for split, indices in splits.items():
        if len(indices) == 0:
            raise ValueError(f"Split {split} is empty")
    y_train = labels_for(rows, splits["train"], target)
    train_counts = dict(Counter(str(item) for item in y_train.tolist()))
    result_rows: List[Dict[str, Any]] = []
    methods = ["metadata_logistic", "tfidf_logistic", "metadata_plus_tfidf_logistic"]
    for method in methods:
        train_x, matrices = build_feature_matrices(
            rows=rows,
            splits=splits,
            method=method,
            metadata_features=metadata_features,
            text_field=text_field,
            tfidf_max_features=tfidf_max_features,
            seed=seed,
        )
        model = train_model(y_train, seed)
        model.fit(train_x, y_train)
        for split, indices in splits.items():
            if split == "train":
                continue
            y_eval = labels_for(rows, indices, target)
            y_pred = np.asarray(model.predict(matrices[split]))
            scores = positive_scores(model, matrices[split], positive_label=positive_label)
            result_rows.append(
                metric_row(
                    method=method,
                    split=split,
                    y_true=y_eval,
                    y_pred=y_pred,
                    scores=scores,
                    train_counts=train_counts,
                    positive_label=positive_label,
                )
            )
    result = {
        "manifest": str(manifest),
        "num_rows": int(len(rows)),
        "target": target,
        "positive_label": positive_label,
        "train_template": train_template,
        "cf_template": cf_template,
        "unseen_template": unseen_template,
        "train_folds": [int(item) for item in train_folds],
        "validation_folds": [int(item) for item in validation_folds],
        "test_folds": [int(item) for item in test_folds],
        "metadata_features": [str(item) for item in metadata_features],
        "tfidf_max_features": int(tfidf_max_features),
        "text_field": text_field,
        "seed": int(seed),
        "split_counts": {split: int(len(indices)) for split, indices in splits.items()},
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
        "# FEVER Text Baselines",
        "",
        f"- Manifest: `{result['manifest']}`",
        f"- Split counts: `{result['split_counts']}`",
        f"- Metadata features: `{result['metadata_features']}`",
        f"- TF-IDF max features: {result['tfidf_max_features']}",
        "",
        "| method | split | n | acc | bal acc | macro-F1 | AUROC | AUPRC | pred+ | "
        "prior-TV | ECE | Brier |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["rows"]:
        lines.append(
            "| {method} | {split} | {n} | {acc} | {bal} | {f1} | {auroc} | {auprc} | "
            "{pred_pos} | {tv} | {ece} | {brier} |".format(
                method=row["method"],
                split=row["split"],
                n=row["n"],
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
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md")
    parser.add_argument("--train-template", default="claim_plain")
    parser.add_argument("--cf-template", default="fact_check")
    parser.add_argument("--unseen-template", default="verification_question")
    parser.add_argument("--train-folds", default="0,1,2")
    parser.add_argument("--validation-folds", default="3")
    parser.add_argument("--test-folds", default="4")
    parser.add_argument("--target", default="target_label")
    parser.add_argument("--positive-label", default="truthful")
    parser.add_argument("--metadata-features", default=",".join(DEFAULT_METADATA_FEATURES))
    parser.add_argument("--tfidf-max-features", type=int, default=20000)
    parser.add_argument("--text-field", default="prompt")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_text_baselines(
        manifest=Path(args.manifest),
        output_json=Path(args.output_json),
        report_md=Path(args.report_md) if args.report_md else None,
        train_template=args.train_template,
        cf_template=args.cf_template,
        unseen_template=args.unseen_template,
        train_folds=parse_int_csv(args.train_folds),
        validation_folds=parse_int_csv(args.validation_folds),
        test_folds=parse_int_csv(args.test_folds),
        target=args.target,
        positive_label=args.positive_label,
        metadata_features=parse_csv(args.metadata_features),
        tfidf_max_features=args.tfidf_max_features,
        text_field=args.text_field,
        seed=args.seed,
    )
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
