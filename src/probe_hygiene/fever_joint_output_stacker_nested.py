"""Fully nested FEVER text/output baseline and activation-increment audit (camera-ready fix).

Replaces the meta-training design of `fever_joint_output_stacker` (supplement Tables 28-29 of the
AAAI-27 submission), which (i) trained the meta classifier on outer-fold OOF base scores whose base
models had seen the meta test fold and (ii) fitted a separate meta classifier per evaluation
template, including the test-only template.

Protocol for each meta outer test fold k (folds are page-component disjoint):

1. Activation configuration: the configuration selected for outer fold k by the frozen nested
   selector (selection used only folds != k).
2. Meta-training features on each development fold j != k come from base models (TF-IDF claim,
   E5 claim, selected activation probe) fit on ID-template rows of folds not in {j, k}.
3. Meta-test features on fold k come from base models refit on ID-template rows of all folds != k.
4. The meta classifier is fit on ID-template rows of folds != k only; its threshold is calibrated
   by leave-one-development-fold-out meta fits inside those folds. It is then applied, frozen, to
   fold k under every evaluation template (ID, development shift, test-only shift).
5. Raw output features (true/false margin, entropy, NLL, top-1 log probability) and metadata
   features are untrained and enter the meta classifier directly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from probe_hygiene.activations import sha256_file
from probe_hygiene.fever_joint_output_stacker import (
    aggregate_prediction_metrics,
    best_balanced_threshold,
    cluster_bootstrap_delta,
    load_extra_output_features,
    load_logit_scores,
    metadata_features,
)
from probe_hygiene.fever_nested_selection import write_json, write_jsonl
from probe_hygiene.fever_score_stacker import (
    selected_configs,
    text_for_indices,
    text_positive_scores,
    train_text_model,
)
from probe_hygiene.probe import labels_for, read_jsonl
from probe_hygiene.robustness_controls import build_classifier
from probe_hygiene.threshold_margin_audit import decision_scores
from probe_hygiene.validated_config_audit import indices_for_template_folds

METHODS = ("text_metadata", "text_output", "text_output_activation")
PROTOCOLS = ("id_selected", "mixed_selected")


def resolve_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


class BaseScorer:
    """Base models fit on ID-template rows of a given fold set."""

    def __init__(
        self,
        *,
        rows: Sequence[Mapping[str, Any]],
        activations: np.ndarray,
        layer_positions: Mapping[int, int],
        sentence_embeddings: np.ndarray,
        embedding_index: Mapping[str, int],
        train_template: str,
        train_folds: Sequence[int],
        target: str,
        positive_label: str,
        tfidf_max_features: int,
        selections: Mapping[str, Mapping[str, Any]],
        seed: int,
    ) -> None:
        self.rows = rows
        self.activations = activations
        self.layer_positions = layer_positions
        self.sentence_embeddings = sentence_embeddings
        self.embedding_index = embedding_index
        self.positive_label = positive_label
        train = indices_for_template_folds(rows, template_id=train_template, folds=list(train_folds))
        y = labels_for(rows, train, target)
        self.vectorizer = TfidfVectorizer(max_features=tfidf_max_features, ngram_range=(1, 2))
        x_text = self.vectorizer.fit_transform(text_for_indices(rows, train))
        self.text_model = train_text_model(y, seed)
        self.text_model.fit(x_text, y)
        self.e5_model = train_text_model(y, seed + 1000)
        self.e5_model.fit(sentence_embeddings[self._e5(train)], y)
        self.activation_models: Dict[str, Tuple[int, Any]] = {}
        for protocol, selection in selections.items():
            layer = int(selection["layer"])
            model = build_classifier(selection["config"], seed + 2000)
            model.fit(activations[train, layer_positions[layer], :], y)
            self.activation_models[protocol] = (layer, model)

    def _e5(self, indices: np.ndarray) -> np.ndarray:
        return np.asarray(
            [self.embedding_index[str(self.rows[int(i)]["semantic_id"])] for i in indices],
            dtype=np.int64,
        )

    def score(self, indices: np.ndarray) -> Dict[str, np.ndarray]:
        out = {
            "tfidf_score": text_positive_scores(
                self.text_model,
                self.vectorizer.transform(text_for_indices(self.rows, indices)),
                positive_label=self.positive_label,
            ),
            "e5_score": text_positive_scores(
                self.e5_model,
                self.sentence_embeddings[self._e5(indices)],
                positive_label=self.positive_label,
            ),
        }
        for protocol, (layer, model) in self.activation_models.items():
            out[f"activation_score::{protocol}"] = decision_scores(
                model, self.activations[indices, self.layer_positions[layer], :], self.positive_label
            )
        return out


def feature_matrix(rows: Sequence[Mapping[str, Any]], method: str, protocol: str) -> np.ndarray:
    text = np.column_stack(
        [
            [float(r["tfidf_score"]) for r in rows],
            [float(r["e5_score"]) for r in rows],
            np.stack([np.asarray(r["metadata_features"]) for r in rows]),
        ]
    )
    if method == "text_metadata":
        return text
    extra = np.stack([np.asarray(r["extra_output_features"]) for r in rows])
    output = np.column_stack([text, [float(r["logit_margin"]) for r in rows], extra])
    if method == "text_output":
        return output
    if method == "text_output_activation":
        return np.column_stack(
            [output, [float(r[f"activation_score::{protocol}"]) for r in rows]]
        )
    raise ValueError(method)


def fit_meta(x: np.ndarray, y: np.ndarray, *, c_value: float, seed: int) -> Any:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c_value, class_weight="balanced", max_iter=5000, random_state=seed),
    )
    model.fit(x, y)
    return model


def build_nested_audit(*, config_path: Path, base_dir: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    templates = [str(t) for t in config["templates"]]
    train_template = str(config.get("train_template", templates[0]))
    positive_label = str(config.get("positive_label", "truthful"))
    negative_label = str(config.get("negative_label", "false"))
    target = str(config.get("target", "target_label"))
    seed = int(config.get("seed", 3905))
    c_value = float(config.get("meta_logistic_c", 1.0))
    hash_dimensions = int(config.get("metadata_hash_dimensions", 32))
    tfidf_max_features = int(config.get("tfidf_max_features", 20000))
    folds = [int(f) for f in config.get("folds", [0, 1, 2, 3, 4])]
    nested_result = json.loads(resolve_path(base_dir, config["nested_result"]).read_text())
    rows = read_jsonl(resolve_path(base_dir, config["metadata"]))
    sentence_embeddings = np.load(resolve_path(base_dir, config["sentence_embeddings"]), mmap_mode="r")
    sentence_rows = read_jsonl(resolve_path(base_dir, config["sentence_metadata"]))
    embedding_index = {str(r["semantic_id"]): i for i, r in enumerate(sentence_rows)}
    template_map = {str(k): str(v) for k, v in config["template_map"].items()}
    logit_scores = load_logit_scores(
        {m: resolve_path(base_dir, p) for m, p in config["logit_predictions"].items()},
        template_map=template_map,
    )
    extra = None
    if config.get("output_feature_arrays"):
        extra = load_extra_output_features(
            {m: resolve_path(base_dir, p) for m, p in config["output_feature_arrays"].items()},
            manifest_path=resolve_path(base_dir, config["output_feature_manifest"]),
            template_map=template_map,
            columns=[int(c) for c in config["output_feature_columns"]],
        )
    # Claim-level metadata taken from the ID-template row so the text+metadata baseline is
    # template-invariant (prompt length otherwise shifts with the wrapper).
    id_meta = {
        str(r["semantic_id"]): metadata_features(r, hash_dimensions=hash_dimensions)
        for r in rows
        if str(r["template_id"]) == train_template
    }
    meta_cache = [id_meta[str(r["semantic_id"])] for r in rows]

    predictions: List[Dict[str, Any]] = []
    fold_records: List[Dict[str, Any]] = []
    for model_spec in config["models"]:
        model_id = str(model_spec["model_id"])
        arrays = np.load(resolve_path(base_dir, model_spec["activations"]))
        activations = arrays["activations"].astype(np.float32)
        layers = [int(x) for x in arrays["layers"].tolist()]
        layer_positions = {layer: i for i, layer in enumerate(layers)}
        if len(rows) != activations.shape[0]:
            raise ValueError("metadata/activation alignment mismatch")
        selections = selected_configs(nested_result, model_id=model_id)

        def row_record(index: int, fold: int, base: Mapping[str, np.ndarray], pos: int) -> Dict[str, Any]:
            row = rows[index]
            template = str(row["template_id"])
            key = (model_id, template, str(row["semantic_id"]))
            rec = {
                "row_index": index,
                "semantic_id": str(row["semantic_id"]),
                "eval_template": template,
                "outer_test_fold": fold,
                "page_component": str(row.get("page_component", row["semantic_id"])),
                "y_true": str(row[target]),
                "logit_margin": float(logit_scores[key]),
                "extra_output_features": (
                    np.asarray(extra[key]) if extra is not None else np.empty(0)
                ),
                "metadata_features": meta_cache[index],
            }
            for name, values in base.items():
                rec[name] = float(values[pos])
            return rec

        for k in folds:
            dev = [f for f in folds if f != k]
            fold_selections = {p: selections[(k, p)] for p in PROTOCOLS}
            common = dict(
                rows=rows,
                activations=activations,
                layer_positions=layer_positions,
                sentence_embeddings=sentence_embeddings,
                embedding_index=embedding_index,
                train_template=train_template,
                target=target,
                positive_label=positive_label,
                tfidf_max_features=tfidf_max_features,
                selections=fold_selections,
            )
            # Meta-training rows: ID template on each dev fold j, base fit on folds not in {j, k}.
            meta_train: List[Dict[str, Any]] = []
            for j in dev:
                inner_train = [f for f in dev if f != j]
                scorer = BaseScorer(train_folds=inner_train, seed=seed + 100 * k + j, **common)
                idx = indices_for_template_folds(rows, template_id=train_template, folds=[j])
                base = scorer.score(idx)
                meta_train.extend(row_record(int(i), j, base, p) for p, i in enumerate(idx))
            # Meta-test rows: all templates on fold k, base refit on all dev folds.
            scorer = BaseScorer(train_folds=dev, seed=seed + 100 * k + 50, **common)
            test_rows: Dict[str, List[Dict[str, Any]]] = {}
            for template in templates:
                idx = indices_for_template_folds(rows, template_id=template, folds=[k])
                base = scorer.score(idx)
                test_rows[template] = [row_record(int(i), k, base, p) for p, i in enumerate(idx)]
            y_meta = np.asarray([r["y_true"] == positive_label for r in meta_train], dtype=np.int64)
            for protocol in PROTOCOLS:
                for m_index, method in enumerate(METHODS):
                    if method != "text_output_activation" and protocol != PROTOCOLS[0]:
                        reuse = True
                    else:
                        reuse = False
                    x_all = feature_matrix(meta_train, method, protocol)
                    calib = np.empty(len(meta_train))
                    for c in dev:
                        mask = np.asarray([r["outer_test_fold"] == c for r in meta_train])
                        model = fit_meta(x_all[~mask], y_meta[~mask], c_value=c_value, seed=seed + 7 * c)
                        calib[mask] = model.predict_proba(x_all[mask])[:, 1]
                    threshold = best_balanced_threshold(y_meta, calib)
                    model = fit_meta(x_all, y_meta, c_value=c_value, seed=seed + 1000 * k + m_index)
                    fold_records.append(
                        {
                            "model_id": model_id,
                            "outer_test_fold": k,
                            "selection_protocol": protocol,
                            "method": method,
                            "selected_layer": int(fold_selections[protocol]["layer"]),
                            "selected_config": dict(fold_selections[protocol]["config"]),
                            "meta_train_template": train_template,
                            "meta_train_rows": len(meta_train),
                            "threshold": float(threshold),
                            "baseline_shared_across_protocols": reuse,
                        }
                    )
                    for template, trows in test_rows.items():
                        x_test = feature_matrix(trows, method, protocol)
                        prob = model.predict_proba(x_test)[:, 1]
                        for r, p_value in zip(trows, prob):
                            pred = positive_label if p_value >= threshold else negative_label
                            predictions.append(
                                {
                                    "model_id": model_id,
                                    "base_selection_protocol": protocol,
                                    "eval_template": template,
                                    "semantic_id": r["semantic_id"],
                                    "outer_test_fold": k,
                                    "page_component": r["page_component"],
                                    "method": method,
                                    "y_true": r["y_true"],
                                    "y_pred": pred,
                                    "probability": float(p_value),
                                    "threshold": float(threshold),
                                }
                            )
            print(f"[nested-stacker] {model_id} fold {k} done", flush=True)

    aggregate, comparisons = [], []
    groups = sorted({(p["model_id"], p["base_selection_protocol"], p["eval_template"]) for p in predictions})
    for model_id, protocol, template in groups:
        by_method = {
            method: [
                p
                for p in predictions
                if p["model_id"] == model_id
                and p["base_selection_protocol"] == protocol
                and p["eval_template"] == template
                and p["method"] == method
            ]
            for method in METHODS
        }
        metrics = {
            method: aggregate_prediction_metrics(
                rs, positive_label=positive_label, negative_label=negative_label
            )
            for method, rs in by_method.items()
        }
        for method, values in metrics.items():
            aggregate.append(
                {
                    "model_id": model_id,
                    "base_selection_protocol": protocol,
                    "eval_template": template,
                    "method": method,
                    **values,
                }
            )
        base, full = metrics["text_output"], metrics["text_output_activation"]
        comparisons.append(
            {
                "model_id": model_id,
                "base_selection_protocol": protocol,
                "eval_template": template,
                "base_method": "text_output",
                "full_method": "text_output_activation",
                "base_metrics": {m: base[m] for m in ("balanced_accuracy", "auroc", "brier")},
                "full_metrics": {m: full[m] for m in ("balanced_accuracy", "auroc", "brier")},
                "deltas": {
                    m: float(full[m]) - float(base[m])
                    for m in ("accuracy", "balanced_accuracy", "auroc", "auprc", "brier", "ece")
                },
                "cluster_bootstrap_95": cluster_bootstrap_delta(
                    by_method["text_output"],
                    by_method["text_output_activation"],
                    positive_label=positive_label,
                    samples=int(config.get("bootstrap_samples", 1000)),
                    seed=seed + len(comparisons),
                ),
            }
        )
    result = {
        "protocol": str(config["protocol"]),
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "cross_fitting": (
            "fully nested: for meta test fold k, configuration selection used only folds != k; "
            "meta-training features on dev fold j come from base models fit on ID rows of folds "
            "not in {j,k}; meta classifier and threshold fit on ID-template rows of folds != k "
            "only and applied frozen to all templates of fold k"
        ),
        "meta_train_template": train_template,
        "aggregate_metrics": aggregate,
        "incremental_comparisons": comparisons,
        "fold_records": fold_records,
    }
    return result, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-predictions", type=Path, required=True)
    args = parser.parse_args()
    result, predictions = build_nested_audit(config_path=args.config, base_dir=args.base_dir)
    write_json(result, args.output_json)
    write_jsonl(predictions, args.output_predictions)


if __name__ == "__main__":
    main()
