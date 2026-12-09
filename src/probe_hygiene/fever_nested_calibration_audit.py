"""Leakage-safe cross-fitted calibration audit for selected FEVER rankers."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)

from probe_hygiene.activations import sha256_file
from probe_hygiene.calibration_baselines import best_balanced_threshold, ece_binary, sigmoid
from probe_hygiene.fever_nested_selection import write_json
from probe_hygiene.probe import labels_for, read_jsonl
from probe_hygiene.robustness_controls import build_classifier
from probe_hygiene.threshold_margin_audit import decision_scores
from probe_hygiene.validated_config_audit import (
    indices_for_template_folds,
    select_row,
    selection_score,
)

DEFAULT_AUDIT_CONTEXT = "phase40_single_inner"
AUDIT_CONTEXTS = {
    "phase40_single_inner": {
        "audit_phase": "phase40",
        "audit_protocol": "phase40_fever_nested_cross_fitted_calibration_v1",
        "selected_rankers_phase": "phase38",
        "selected_rankers_label": "Phase 38",
        "selected_rankers_protocol": "single_inner_holdout",
        "description": "Phase 40 audit of Phase 38 selected rankers",
        "report_title": "Phase 40 FEVER Nested Cross-Fitted Calibration Audit",
        "fixed_baseline_source": "frozen_phase40_fixed_baseline",
    },
    "phase58_inner4": {
        "audit_phase": "phase58",
        "audit_protocol": "phase58_fever_inner4_cross_fitted_calibration_v1",
        "selected_rankers_phase": "phase57",
        "selected_rankers_label": "Phase 57",
        "selected_rankers_protocol": "true_inner_4fold_cv",
        "description": "Phase 58 audit of Phase 57 selected rankers",
        "report_title": (
            "Phase 58 FEVER Inner-Four-Fold Selected-Ranker Cross-Fitted Calibration Audit"
        ),
        "fixed_baseline_source": "frozen_phase58_fixed_baseline",
    },
}
AUDIT_PROTOCOL = AUDIT_CONTEXTS[DEFAULT_AUDIT_CONTEXT]["audit_protocol"]
PHASE38_FOLD_PROTOCOL = "phase38_all_evidence_page_component_disjoint_v2"
PHASE38_FOLDS = (0, 1, 2, 3, 4)
PHASE38_TEMPLATES = ("claim_plain", "fact_check", "verification_question")
RANKER_PROTOCOLS = ("fixed_l28_ridge_alpha_1", "id_selected", "mixed_selected")
CALIBRATION_IMPLEMENTATION = {
    "outer_development": "all configured folds except the outer test fold",
    "oof_training": "three development claim_plain folds",
    "oof_scoring": "held-out development claim_plain and paired fact_check",
    "outer_test_access_during_calibration": False,
    "mixed_weighting": (
        "paired templates equally weighted; one ID and one fact_check row per semantic_id"
    ),
    "probability_convention": (
        "calibrators predict positive iff probability >= 0.5; threshold-only methods use "
        "their frozen raw-score threshold"
    ),
    "ranking_metrics": "AUROC and AUPRC use the raw ranker score within each outer fold",
    "probability_metrics": (
        "Brier and ECE apply only to intercept-only, Platt, and isotonic probabilities; "
        "native-zero and balanced-threshold methods are threshold-only"
    ),
    "aggregate": "outer-fold size-weighted metric means; confusion counts are summed",
}


def canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def binary_labels(labels: Sequence[Any], positive_label: str) -> np.ndarray:
    return np.asarray(
        [1 if str(item) == str(positive_label) else 0 for item in labels],
        dtype=np.int64,
    )


def fit_intercept_only(
    scores: np.ndarray,
    y_true: np.ndarray,
    *,
    tolerance: float = 1e-12,
    max_iterations: int = 256,
) -> float:
    """Fit b in P(Y=1|s)=sigmoid(s+b) by monotone bisection."""
    values = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(y_true, dtype=np.float64)
    if values.ndim != 1 or labels.ndim != 1 or len(values) != len(labels) or not len(values):
        raise ValueError("Intercept-only calibration requires equal non-empty 1D inputs")
    prevalence = float(np.mean(labels))
    if not 0.0 < prevalence < 1.0:
        raise ValueError("Intercept-only calibration requires both classes")
    radius = max(50.0, float(np.max(np.abs(values))) + 50.0)
    low, high = -radius, radius
    for _ in range(int(max_iterations)):
        midpoint = (low + high) / 2.0
        difference = float(np.mean(sigmoid(values + midpoint)) - prevalence)
        if abs(difference) <= tolerance:
            return float(midpoint)
        if difference < 0.0:
            low = midpoint
        else:
            high = midpoint
    return float((low + high) / 2.0)


def fit_platt(scores: np.ndarray, y_true: np.ndarray, *, seed: int) -> Tuple[float, float]:
    values = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(y_true, dtype=np.int64)
    if len(np.unique(labels)) != 2:
        raise ValueError("Platt calibration requires both classes")
    model = LogisticRegression(random_state=int(seed), max_iter=5000)
    model.fit(values.reshape(-1, 1), labels)
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def _finite_balanced_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    threshold = float(best_balanced_threshold(y_true, scores))
    if math.isfinite(threshold):
        return threshold
    scale = max(1.0, float(np.max(np.abs(scores))))
    if threshold > 0.0:
        return float(np.max(scores) + scale * 1e-9)
    return float(np.min(scores) - scale * 1e-9)


def _isotonic_threshold(model: IsotonicRegression) -> Tuple[Optional[float], str]:
    probabilities = np.asarray(model.y_thresholds_, dtype=np.float64)
    thresholds = np.asarray(model.X_thresholds_, dtype=np.float64)
    eligible = np.flatnonzero(probabilities >= 0.5)
    if not len(eligible):
        return None, "all_negative"
    upper_index = int(eligible[0])
    if upper_index == 0:
        return None, "all_positive_at_observed_minimum"
    lower_index = upper_index - 1
    lower_probability = float(probabilities[lower_index])
    upper_probability = float(probabilities[upper_index])
    lower_threshold = float(thresholds[lower_index])
    upper_threshold = float(thresholds[upper_index])
    fraction = (0.5 - lower_probability) / (upper_probability - lower_probability)
    threshold = lower_threshold + fraction * (upper_threshold - lower_threshold)
    return float(threshold), "interpolated_raw_score_where_isotonic_probability_equals_0.5"


@dataclass
class FittedOperatingPoint:
    method: str
    development_source: str
    kind: str
    probability_definition: str
    slope: Optional[float]
    intercept: Optional[float]
    raw_score_threshold: Optional[float]
    threshold_rule: str
    isotonic: Optional[IsotonicRegression] = None

    @property
    def probability_metrics_applicable(self) -> bool:
        return self.kind in {"linear_logit", "isotonic"}

    def predict_probability(self, scores: np.ndarray) -> np.ndarray:
        values = np.asarray(scores, dtype=np.float64)
        if self.kind == "linear_logit":
            if self.slope is None or self.intercept is None:
                raise RuntimeError("Linear-logit operating point is missing parameters")
            return sigmoid(self.slope * values + self.intercept)
        if self.kind == "isotonic" and self.isotonic is not None:
            return np.asarray(self.isotonic.predict(values), dtype=np.float64)
        if self.kind == "threshold_only":
            raise RuntimeError(
                f"{self.method} is threshold-only and does not define calibrated probabilities"
            )
        raise RuntimeError(f"Unknown fitted operating point kind: {self.kind}")

    def predict_positive(self, scores: np.ndarray) -> np.ndarray:
        values = np.asarray(scores, dtype=np.float64)
        if self.kind == "threshold_only":
            if self.raw_score_threshold is None:
                raise RuntimeError(f"{self.method} is missing its raw-score threshold")
            return (values >= float(self.raw_score_threshold)).astype(np.int64)
        return (self.predict_probability(values) >= 0.5).astype(np.int64)

    def record(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "method": self.method,
            "development_source": self.development_source,
            "probability_definition": self.probability_definition,
            "probability_metrics_applicable": self.probability_metrics_applicable,
            "probability_slope": self.slope,
            "probability_intercept": self.intercept,
            "raw_score_threshold": self.raw_score_threshold,
            "threshold_rule": self.threshold_rule,
        }
        if self.isotonic is not None:
            result["isotonic_x_thresholds"] = [
                float(item) for item in self.isotonic.X_thresholds_.tolist()
            ]
            result["isotonic_y_thresholds"] = [
                float(item) for item in self.isotonic.y_thresholds_.tolist()
            ]
        return result


def fit_operating_points(
    *,
    id_scores: np.ndarray,
    id_y: np.ndarray,
    mixed_scores: np.ndarray,
    mixed_y: np.ndarray,
    seed: int,
) -> List[FittedOperatingPoint]:
    id_scores = np.asarray(id_scores, dtype=np.float64)
    id_y = np.asarray(id_y, dtype=np.int64)
    mixed_scores = np.asarray(mixed_scores, dtype=np.float64)
    mixed_y = np.asarray(mixed_y, dtype=np.int64)
    for name, scores, labels in [
        ("ID", id_scores, id_y),
        ("mixed", mixed_scores, mixed_y),
    ]:
        if len(scores) != len(labels) or not len(scores):
            raise ValueError(f"{name} calibration inputs must be equal and non-empty")
        if len(np.unique(labels)) != 2:
            raise ValueError(f"{name} calibration requires both classes")

    points = [
        FittedOperatingPoint(
            method="native_zero",
            development_source="none",
            kind="threshold_only",
            probability_definition="inapplicable: native raw-score threshold only",
            slope=None,
            intercept=None,
            raw_score_threshold=0.0,
            threshold_rule="raw_score >= 0",
        )
    ]
    sources = [("id", id_scores, id_y), ("mixed", mixed_scores, mixed_y)]
    for source, scores, labels in sources:
        threshold = _finite_balanced_threshold(labels, scores)
        points.append(
            FittedOperatingPoint(
                method=f"balanced_threshold_{source}",
                development_source=source,
                kind="threshold_only",
                probability_definition=(
                    "inapplicable: development-selected raw-score threshold only"
                ),
                slope=None,
                intercept=None,
                raw_score_threshold=threshold,
                threshold_rule="raw_score >= development_balanced_threshold",
            )
        )
    for offset, (source, scores, labels) in enumerate(sources):
        intercept = fit_intercept_only(scores, labels)
        points.append(
            FittedOperatingPoint(
                method=f"intercept_only_{source}",
                development_source=source,
                kind="linear_logit",
                probability_definition="sigmoid(raw_score + fitted_intercept); slope fixed at 1",
                slope=1.0,
                intercept=intercept,
                raw_score_threshold=-intercept,
                threshold_rule="calibrated_probability >= 0.5",
            )
        )
        slope, platt_intercept = fit_platt(scores, labels, seed=seed + offset)
        points.append(
            FittedOperatingPoint(
                method=f"platt_{source}",
                development_source=source,
                kind="linear_logit",
                probability_definition="sigmoid(fitted_slope * raw_score + fitted_intercept)",
                slope=slope,
                intercept=platt_intercept,
                raw_score_threshold=(
                    float(-platt_intercept / slope) if abs(slope) > 1e-15 else None
                ),
                threshold_rule="calibrated_probability >= 0.5",
            )
        )
        isotonic = IsotonicRegression(out_of_bounds="clip")
        isotonic.fit(scores, labels)
        iso_threshold, iso_rule = _isotonic_threshold(isotonic)
        points.append(
            FittedOperatingPoint(
                method=f"isotonic_{source}",
                development_source=source,
                kind="isotonic",
                probability_definition="isotonic(raw_score), clipped outside development range",
                slope=None,
                intercept=None,
                raw_score_threshold=iso_threshold,
                threshold_rule=iso_rule,
                isotonic=isotonic,
            )
        )
    return points


def validate_phase38_manifest(
    rows: Sequence[Mapping[str, Any]],
    *,
    target: str,
) -> Dict[str, Any]:
    """Validate the frozen page-component V2 manifest before constructing any split."""
    if not rows:
        raise ValueError("Phase 38 manifest is empty")
    by_semantic: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    seen_pairs = set()
    component_folds: Dict[str, set[int]] = defaultdict(set)
    page_folds: Dict[str, set[int]] = defaultdict(set)
    observed_folds = set()
    observed_templates = set()
    for row in rows:
        if str(row.get("fold_protocol", "")) != PHASE38_FOLD_PROTOCOL:
            raise ValueError(
                f"Every manifest row must use fold_protocol={PHASE38_FOLD_PROTOCOL}"
            )
        semantic_id = str(row.get("semantic_id", "")).strip()
        template = str(row.get("template_id", "")).strip()
        component = str(row.get("page_component", "")).strip()
        label = str(row.get(target, "")).strip()
        if not semantic_id or not component or not label:
            raise ValueError(
                f"Every manifest row needs semantic_id, page_component, and {target}"
            )
        if template not in PHASE38_TEMPLATES:
            raise ValueError(f"Unexpected Phase 38 template: {template!r}")
        try:
            semantic_fold = int(row["semantic_fold"])
            page_fold = int(row["page_fold"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "Every manifest row needs integer semantic_fold and page_fold"
            ) from error
        if semantic_fold not in PHASE38_FOLDS or page_fold != semantic_fold:
            raise ValueError(
                f"Invalid or inconsistent semantic/page fold for {semantic_id}: "
                f"{semantic_fold}/{page_fold}"
            )
        raw_pages = row.get("evidence_wiki_urls")
        if not isinstance(raw_pages, list):
            raise ValueError("Every manifest row needs an evidence_wiki_urls list")
        pages = tuple(sorted({str(page).strip() for page in raw_pages if str(page).strip()}))
        if list(pages) != raw_pages:
            raise ValueError(
                f"evidence_wiki_urls must be unique, sorted strings for {semantic_id}/{template}"
            )
        pair = (semantic_id, template)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate semantic/template row: {pair}")
        seen_pairs.add(pair)
        by_semantic[semantic_id].append(row)
        observed_folds.add(semantic_fold)
        observed_templates.add(template)
        component_folds[component].add(semantic_fold)
        for page in pages:
            page_folds[page].add(semantic_fold)

    if observed_folds != set(PHASE38_FOLDS):
        raise ValueError(f"Manifest must contain exactly folds {list(PHASE38_FOLDS)}")
    if observed_templates != set(PHASE38_TEMPLATES):
        raise ValueError(f"Manifest must contain exactly templates {list(PHASE38_TEMPLATES)}")
    for semantic_id, semantic_rows in by_semantic.items():
        if len(semantic_rows) != len(PHASE38_TEMPLATES) or {
            str(row["template_id"]) for row in semantic_rows
        } != set(PHASE38_TEMPLATES):
            raise ValueError(
                f"Semantic item {semantic_id} must have exactly one row for each Phase 38 template"
            )
        signatures = {
            (
                int(row["semantic_fold"]),
                int(row["page_fold"]),
                str(row[target]),
                str(row["page_component"]),
                tuple(row["evidence_wiki_urls"]),
            )
            for row in semantic_rows
        }
        if len(signatures) != 1:
            raise ValueError(f"Semantic item {semantic_id} is inconsistent across templates")

    overlapping_components = sorted(
        component for component, folds in component_folds.items() if len(folds) != 1
    )
    overlapping_pages = sorted(page for page, folds in page_folds.items() if len(folds) != 1)
    if overlapping_components or overlapping_pages:
        raise ValueError(
            "Page components or evidence pages cross outer folds: "
            f"components={overlapping_components[:5]}, pages={overlapping_pages[:5]}"
        )
    return {
        "fold_protocol": PHASE38_FOLD_PROTOCOL,
        "folds": list(PHASE38_FOLDS),
        "templates": list(PHASE38_TEMPLATES),
        "row_count": int(len(rows)),
        "semantic_item_count": int(len(by_semantic)),
        "page_component_count": int(len(component_folds)),
        "evidence_page_count": int(len(page_folds)),
        "cross_fold_page_component_overlap": 0,
        "cross_fold_evidence_page_overlap": 0,
    }


def _candidate_row(candidate: Mapping[str, Any]) -> Dict[str, Any]:
    required = ("layer", "config", "id_validation_accuracy", "cf_validation_accuracy")
    missing = [field for field in required if field not in candidate]
    if missing:
        raise ValueError(f"Nested candidate is missing required fields: {missing}")
    return {
        "layer": int(candidate["layer"]),
        "config": dict(candidate["config"]),
        "metrics": {
            "id_validation": {"accuracy": float(candidate["id_validation_accuracy"])},
            "cf_validation": {"accuracy": float(candidate["cf_validation_accuracy"])},
        },
    }


def selected_config_mapping(
    nested_result: Mapping[str, Any],
    *,
    model_id: str,
    folds: Sequence[int],
) -> Dict[Tuple[int, str], Dict[str, Any]]:
    matches = [
        model for model in nested_result.get("models", []) if str(model.get("model_id")) == model_id
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one nested model for model_id={model_id!r}")
    model = matches[0]
    mapping: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for row in model.get("selections", []):
        if str(row.get("run_id")) != "nested":
            continue
        protocol = str(row.get("selection_protocol"))
        if protocol not in {"id_selected", "mixed_selected"}:
            continue
        key = (int(row["outer_test_fold"]), protocol)
        if key in mapping:
            raise ValueError(f"Duplicate nested selected config for {model_id} {key}")
        mapping[key] = {
            "layer": int(row["layer"]),
            "config": dict(row["config"]),
            "source_selection": dict(row),
        }
    expected = {
        (int(fold), protocol)
        for fold in folds
        for protocol in ("id_selected", "mixed_selected")
    }
    if set(mapping) != expected:
        missing = sorted(expected - set(mapping))
        extra = sorted(set(mapping) - expected)
        raise ValueError(
            f"Incomplete nested selected config mapping; missing={missing}, extra={extra}"
        )

    summaries: Dict[int, Mapping[str, Any]] = {}
    for summary in model.get("candidate_summaries", []):
        fold = int(summary["outer_test_fold"])
        if fold in summaries:
            raise ValueError(f"Duplicate nested candidate summary for {model_id} fold {fold}")
        summaries[fold] = summary
    expected_folds = {int(fold) for fold in folds}
    if set(summaries) != expected_folds:
        raise ValueError(
            f"Incomplete nested candidate summaries for {model_id}; "
            f"expected={sorted(expected_folds)}, actual={sorted(summaries)}"
        )
    fold_list = [int(fold) for fold in folds]
    selection_protocol = str(
        nested_result.get("nested_selection_protocol", {}).get(
            "name", "single_inner_holdout"
        )
    )
    for outer_index, outer_fold in enumerate(fold_list):
        summary = summaries[outer_fold]
        refit_folds = [fold for fold in fold_list if fold != outer_fold]
        if selection_protocol == "true_inner_4fold_cv":
            inner_folds = [int(fold) for fold in summary.get("inner_validation_folds", [])]
            inner_train_by_fold = {
                str(key): [int(fold) for fold in value]
                for key, value in summary.get(
                    "inner_train_folds_by_validation_fold", {}
                ).items()
            }
            expected_inner_folds = refit_folds
            expected_inner_train_by_fold = {
                str(validation): [
                    fold for fold in refit_folds if fold != validation
                ]
                for validation in refit_folds
            }
            if (
                inner_folds != expected_inner_folds
                or inner_train_by_fold != expected_inner_train_by_fold
            ):
                raise ValueError(
                    "Candidate-summary inner folds disagree with true inner-four-fold "
                    f"protocol for {model_id}/fold-{outer_fold}"
                )
        elif selection_protocol == "single_inner_holdout":
            inner_fold = fold_list[(outer_index - 1) % len(fold_list)]
            inner_train_folds = [
                fold for fold in fold_list if fold not in {outer_fold, inner_fold}
            ]
            if int(summary.get("inner_validation_fold", -1)) != inner_fold or [
                int(fold) for fold in summary.get("inner_train_folds", [])
            ] != inner_train_folds:
                raise ValueError(
                    "Candidate-summary inner folds disagree with frozen single-inner rotation "
                    f"for {model_id}/fold-{outer_fold}"
                )
        else:
            raise ValueError(f"Unsupported nested selection protocol: {selection_protocol}")
        candidates = [_candidate_row(candidate) for candidate in summary.get("candidates", [])]
        if not candidates:
            raise ValueError(f"No nested candidates for {model_id}/fold-{outer_fold}")
        for protocol in ("id_selected", "mixed_selected"):
            winner = select_row(candidates, protocol)
            serialized = mapping[(outer_fold, protocol)]["source_selection"]
            expected_objective = float(selection_score(winner["metrics"], protocol))
            expected_id_accuracy = float(winner["metrics"]["id_validation"]["accuracy"])
            expected_cf_accuracy = float(winner["metrics"]["cf_validation"]["accuracy"])
            winner_matches = (
                str(serialized.get("model_id", "")) == model_id
                and int(serialized.get("layer", -1)) == int(winner["layer"])
                and dict(serialized.get("config", {})) == dict(winner["config"])
                and float(serialized.get("selection_score", math.nan)) == expected_objective
                and float(serialized.get("id_validation_accuracy", math.nan))
                == expected_id_accuracy
                and float(serialized.get("cf_validation_accuracy", math.nan))
                == expected_cf_accuracy
                and [int(fold) for fold in serialized.get("refit_folds", [])] == refit_folds
            )
            if selection_protocol == "true_inner_4fold_cv":
                winner_matches = winner_matches and [
                    int(fold) for fold in serialized.get("inner_validation_folds", [])
                ] == expected_inner_folds and {
                    str(key): [int(fold) for fold in value]
                    for key, value in serialized.get(
                        "inner_train_folds_by_validation_fold", {}
                    ).items()
                } == expected_inner_train_by_fold
            else:
                winner_matches = (
                    winner_matches
                    and int(serialized.get("inner_validation_fold", -1)) == inner_fold
                    and [int(fold) for fold in serialized.get("inner_train_folds", [])]
                    == inner_train_folds
                )
            if not winner_matches:
                raise ValueError(
                    "Replayed nested selection disagrees with serialized winner/objective/folds "
                    f"for {model_id}/{protocol}/fold-{outer_fold}"
                )
    return mapping


def _scored_rows(
    *,
    model: Any,
    activations: np.ndarray,
    layer_position: int,
    rows: Sequence[Mapping[str, Any]],
    indices: np.ndarray,
    fold: int,
    template: str,
    target: str,
    positive_label: str,
) -> List[Dict[str, Any]]:
    scores = decision_scores(model, activations[indices, layer_position, :], positive_label)
    labels = labels_for(rows, indices, target)
    output = []
    for index, label, score in zip(indices, labels, scores):
        metadata = rows[int(index)]
        output.append(
            {
                "row_index": int(index),
                "semantic_id": str(metadata.get("semantic_id")),
                "development_fold": int(fold),
                "template": str(template),
                "y_true": str(label),
                "score": float(score),
            }
        )
    return output


def cross_fitted_development_scores(
    *,
    activations: np.ndarray,
    layer_positions: Mapping[int, int],
    rows: Sequence[Mapping[str, Any]],
    folds: Sequence[int],
    outer_test_fold: int,
    layer: int,
    config: Mapping[str, Any],
    target: str,
    positive_label: str,
    seed: int,
    id_template: str = "claim_plain",
    mixed_template: str = "fact_check",
) -> Dict[str, Any]:
    if int(layer) not in layer_positions:
        raise ValueError(f"Selected layer {layer} is absent from the activation NPZ")
    development_folds = [int(fold) for fold in folds if int(fold) != int(outer_test_fold)]
    if len(development_folds) != 4:
        raise ValueError("Cross-fitted calibration requires exactly four development folds")
    id_rows: List[Dict[str, Any]] = []
    mixed_rows: List[Dict[str, Any]] = []
    oof_records: List[Dict[str, Any]] = []
    for held_out in development_folds:
        training_folds = [fold for fold in development_folds if fold != held_out]
        if int(outer_test_fold) in training_folds or int(outer_test_fold) == int(held_out):
            raise AssertionError("Outer test fold entered development cross-fitting")
        train_indices = indices_for_template_folds(
            rows,
            template_id=id_template,
            folds=training_folds,
        )
        if not len(train_indices):
            raise ValueError(f"Empty OOF training slice for held-out development fold {held_out}")
        y_train = labels_for(rows, train_indices, target)
        if len({str(item) for item in y_train.tolist()}) != 2:
            raise ValueError("Every OOF training slice must contain both classes")
        model = build_classifier(config, seed + int(outer_test_fold) * 100 + int(held_out))
        model.fit(activations[train_indices, layer_positions[int(layer)], :], y_train)
        fold_scored: Dict[str, List[Dict[str, Any]]] = {}
        for template in (id_template, mixed_template):
            eval_indices = indices_for_template_folds(
                rows,
                template_id=template,
                folds=[held_out],
            )
            if not len(eval_indices):
                raise ValueError(f"Empty OOF score slice for fold={held_out}, template={template}")
            fold_scored[template] = _scored_rows(
                model=model,
                activations=activations,
                layer_position=layer_positions[int(layer)],
                rows=rows,
                indices=eval_indices,
                fold=held_out,
                template=template,
                target=target,
                positive_label=positive_label,
            )
        id_by_semantic = {row["semantic_id"]: row for row in fold_scored[id_template]}
        mixed_by_semantic = {row["semantic_id"]: row for row in fold_scored[mixed_template]}
        if len(id_by_semantic) != len(fold_scored[id_template]) or len(mixed_by_semantic) != len(
            fold_scored[mixed_template]
        ):
            raise ValueError("Development template rows must have unique semantic_id within a fold")
        if set(id_by_semantic) != set(mixed_by_semantic):
            raise ValueError(f"Unpaired ID/fact_check development rows in fold {held_out}")
        for semantic_id in sorted(id_by_semantic):
            if id_by_semantic[semantic_id]["y_true"] != mixed_by_semantic[semantic_id]["y_true"]:
                raise ValueError(f"Paired development target mismatch for {semantic_id}")
        id_rows.extend(fold_scored[id_template])
        for semantic_id in sorted(id_by_semantic):
            mixed_rows.extend([id_by_semantic[semantic_id], mixed_by_semantic[semantic_id]])
        oof_records.append(
            {
                "outer_test_fold": int(outer_test_fold),
                "held_out_development_fold": int(held_out),
                "training_folds": training_folds,
                "training_template": id_template,
                "scored_templates": [id_template, mixed_template],
                "train_n": int(len(train_indices)),
                "id_score_n": int(len(fold_scored[id_template])),
                "fact_check_score_n": int(len(fold_scored[mixed_template])),
                "outer_test_rows_used": 0,
            }
        )
    return {"id_rows": id_rows, "mixed_rows": mixed_rows, "oof_records": oof_records}


def _calibration_diagnostic(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    seed: int,
) -> Tuple[Optional[float], Optional[float]]:
    if len(np.unique(y_true)) != 2:
        return None, None
    clipped = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-8, 1.0 - 1e-8)
    logits = np.log(clipped / (1.0 - clipped))
    model = LogisticRegression(C=1e6, random_state=int(seed), max_iter=5000)
    model.fit(logits.reshape(-1, 1), y_true)
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def evaluation_metrics(
    *,
    y_true: np.ndarray,
    raw_scores: np.ndarray,
    probabilities: Optional[np.ndarray],
    predictions: Optional[np.ndarray] = None,
    ece_bins: int,
    seed: int,
) -> Dict[str, Any]:
    labels = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(raw_scores, dtype=np.float64)
    probability_metrics_applicable = probabilities is not None
    if probability_metrics_applicable:
        probs = np.clip(np.asarray(probabilities, dtype=np.float64), 0.0, 1.0)
        resolved_predictions = (probs >= 0.5).astype(np.int64)
        calibration_slope, calibration_intercept = _calibration_diagnostic(
            labels,
            probs,
            seed=seed,
        )
        brier = float(brier_score_loss(labels, probs))
        ece = float(ece_binary(labels, probs, bins=int(ece_bins)))
    else:
        if predictions is None:
            raise ValueError("Threshold-only evaluation requires explicit predictions")
        resolved_predictions = np.asarray(predictions, dtype=np.int64)
        if resolved_predictions.shape != labels.shape:
            raise ValueError("Threshold-only predictions must align with labels")
        calibration_slope = None
        calibration_intercept = None
        brier = None
        ece = None
    true_positive = int(np.sum((labels == 1) & (resolved_predictions == 1)))
    false_positive = int(np.sum((labels == 0) & (resolved_predictions == 1)))
    true_negative = int(np.sum((labels == 0) & (resolved_predictions == 0)))
    false_negative = int(np.sum((labels == 1) & (resolved_predictions == 0)))
    both_classes = len(np.unique(labels)) == 2
    return {
        "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, resolved_predictions)),
        "balanced_accuracy": (
            float(balanced_accuracy_score(labels, resolved_predictions)) if both_classes else None
        ),
        "auroc": float(roc_auc_score(labels, scores)) if both_classes else None,
        "auprc": float(average_precision_score(labels, scores)) if both_classes else None,
        "brier": brier,
        "ece": ece,
        "probability_metrics_applicable": probability_metrics_applicable,
        "probability_metrics_inapplicable_reason": (
            None if probability_metrics_applicable else "threshold_only_operating_point"
        ),
        "predicted_positive_rate": float(np.mean(resolved_predictions)),
        "false_positive_rate": (
            float(false_positive / (false_positive + true_negative))
            if false_positive + true_negative
            else None
        ),
        "false_negative_rate": (
            float(false_negative / (false_negative + true_positive))
            if false_negative + true_positive
            else None
        ),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "calibration_slope": calibration_slope,
        "calibration_intercept": calibration_intercept,
        "calibration_diagnostic_definition": (
            "logistic MLE-like diagnostic: y ~ logit(calibrated_probability), C=1e6"
            if probability_metrics_applicable
            else "inapplicable: threshold-only operating point"
        ),
        "ranking_score": "raw_ranker_score",
        "probability_score": (
            "operating_point_calibrated_probability"
            if probability_metrics_applicable
            else "inapplicable_threshold_only"
        ),
    }


def aggregate_fold_metrics(metric_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    keys = ("model_id", "ranker_protocol", "operating_point", "eval_template")
    grouped: Dict[Tuple[str, str, str, str], List[Mapping[str, Any]]] = {}
    for row in metric_rows:
        key = tuple(str(row[name]) for name in keys)
        grouped.setdefault(key, []).append(row)
    output: List[Dict[str, Any]] = []
    mean_metrics = [
        "accuracy",
        "balanced_accuracy",
        "auroc",
        "auprc",
        "brier",
        "ece",
        "predicted_positive_rate",
        "calibration_slope",
        "calibration_intercept",
    ]
    for key, rows in sorted(grouped.items()):
        total_n = sum(int(row["n"]) for row in rows)
        applicability = {bool(row["probability_metrics_applicable"]) for row in rows}
        if len(applicability) != 1:
            raise ValueError(f"Inconsistent probability-metric applicability for aggregate {key}")
        probability_metrics_applicable = applicability.pop()
        result: Dict[str, Any] = {
            name: value for name, value in zip(keys, key)
        }
        result.update(
            {
                "outer_fold_count": len(rows),
                "n": total_n,
                "metric_aggregation": "outer_fold_size_weighted_mean",
                "ranking_score": "raw_ranker_score",
                "operating_point_does_not_change_raw_ranking": True,
                "probability_metrics_applicable": probability_metrics_applicable,
                "probability_metrics_inapplicable_reason": (
                    None
                    if probability_metrics_applicable
                    else "threshold_only_operating_point"
                ),
                "raw_score_threshold": None,
                "raw_score_threshold_aggregation": "fold_specific_not_pooled",
            }
        )
        for metric in mean_metrics:
            available = [row for row in rows if row.get(metric) is not None]
            denominator = sum(int(row["n"]) for row in available)
            result[metric] = (
                float(
                    sum(float(row[metric]) * int(row["n"]) for row in available) / denominator
                )
                if denominator
                else None
            )
        for metric in ("true_positive", "false_positive", "true_negative", "false_negative"):
            result[metric] = int(sum(int(row[metric]) for row in rows))
        fp = result["false_positive"]
        tn = result["true_negative"]
        fn = result["false_negative"]
        tp = result["true_positive"]
        result["false_positive_rate"] = float(fp / (fp + tn)) if fp + tn else None
        result["false_negative_rate"] = float(fn / (fn + tp)) if fn + tp else None
        output.append(result)
    return output


def _resolve_model_id(
    nested_result: Mapping[str, Any],
    model_id: Optional[str],
) -> str:
    available = [str(model.get("model_id")) for model in nested_result.get("models", [])]
    if model_id is not None:
        if str(model_id) not in available:
            raise ValueError(f"Unknown model_id={model_id!r}; available={available}")
        return str(model_id)
    if len(available) != 1:
        raise ValueError("--model-id is required when the nested result contains multiple models")
    return available[0]


def _expected_hash(
    nested_result: Mapping[str, Any],
    model: Mapping[str, Any],
    *,
    model_id: str,
    model_field: str,
    top_level_field: str,
) -> Optional[str]:
    recorded = []
    model_value = model.get(model_field)
    if model_value is not None:
        recorded.append(str(model_value))
    top_level = nested_result.get(top_level_field)
    if isinstance(top_level, Mapping) and top_level.get(model_id) is not None:
        recorded.append(str(top_level[model_id]))
    if len(set(recorded)) > 1:
        raise ValueError(f"Conflicting nested-result provenance for {model_id} {model_field}")
    return recorded[0] if recorded else None


def build_fever_nested_calibration_audit(
    *,
    nested_result_path: Path,
    manifest_path: Path,
    activations_path: Path,
    model_id: Optional[str] = None,
    seed: int = 40,
    ece_bins: int = 10,
    audit_context: str = DEFAULT_AUDIT_CONTEXT,
) -> Dict[str, Any]:
    nested_result = json.loads(nested_result_path.read_text(encoding="utf-8"))
    if audit_context not in AUDIT_CONTEXTS:
        raise ValueError(
            f"Unknown audit_context={audit_context!r}; available={sorted(AUDIT_CONTEXTS)}"
        )
    context = dict(AUDIT_CONTEXTS[audit_context])
    nested_selection_protocol = str(
        nested_result.get("nested_selection_protocol", {}).get(
            "name", "single_inner_holdout"
        )
    )
    if nested_selection_protocol != context["selected_rankers_protocol"]:
        raise ValueError(
            f"Audit context {audit_context!r} requires selected-ranker protocol "
            f"{context['selected_rankers_protocol']!r}, got {nested_selection_protocol!r}"
        )
    folds = [int(item) for item in nested_result.get("folds", [])]
    if tuple(folds) != PHASE38_FOLDS:
        raise ValueError(f"Calibration audit requires folds {list(PHASE38_FOLDS)} in order")
    templates = [str(item) for item in nested_result.get("templates", [])]
    if tuple(templates) != PHASE38_TEMPLATES:
        raise ValueError(
            f"Calibration audit requires templates {list(PHASE38_TEMPLATES)} in order"
        )
    target = str(nested_result.get("target", "target_label"))
    positive_label = str(nested_result.get("positive_label", "truthful"))
    resolved_model_id = _resolve_model_id(nested_result, model_id)
    nested_models = [
        model
        for model in nested_result["models"]
        if str(model.get("model_id")) == resolved_model_id
    ]
    nested_model = nested_models[0]
    nested_sha256 = sha256_file(nested_result_path)
    manifest_sha256 = sha256_file(manifest_path)
    activations_sha256 = sha256_file(activations_path)
    expected_manifest = _expected_hash(
        nested_result,
        nested_model,
        model_id=resolved_model_id,
        model_field="metadata_sha256",
        top_level_field="metadata_sha256_by_model",
    )
    expected_activations = _expected_hash(
        nested_result,
        nested_model,
        model_id=resolved_model_id,
        model_field="activations_sha256",
        top_level_field="activation_sha256_by_model",
    )
    if expected_manifest is None:
        raise ValueError("Nested result is missing mandatory manifest SHA-256 provenance")
    if expected_manifest != manifest_sha256:
        raise ValueError("Manifest SHA-256 does not match the nested result")
    if expected_activations is not None and expected_activations != activations_sha256:
        raise ValueError("Activation SHA-256 does not match the nested result")

    rows = read_jsonl(manifest_path)
    manifest_integrity = validate_phase38_manifest(rows, target=target)
    selection_mappings: Dict[str, Dict[Tuple[int, str], Dict[str, Any]]] = {}
    model_ids = [str(model.get("model_id")) for model in nested_result.get("models", [])]
    if len(model_ids) != len(set(model_ids)):
        raise ValueError("Nested result contains duplicate model IDs")
    for nested_model_row in nested_result.get("models", []):
        nested_model_id = str(nested_model_row.get("model_id"))
        selection_mappings[nested_model_id] = selected_config_mapping(
            nested_result,
            model_id=nested_model_id,
            folds=folds,
        )

    arrays = np.load(activations_path)
    activations = arrays["activations"].astype(np.float32)
    available_layers = [int(item) for item in arrays["layers"].tolist()]
    layer_positions = {layer: position for position, layer in enumerate(available_layers)}
    if activations.ndim != 3 or len(rows) != activations.shape[0]:
        raise ValueError("Manifest and activation rows are not aligned")
    if 28 not in layer_positions:
        raise ValueError("Fixed L28 Ridge baseline requires layer 28 in the activation NPZ")

    selections = selection_mappings[resolved_model_id]

    fold_results: List[Dict[str, Any]] = []
    metric_rows: List[Dict[str, Any]] = []
    selection_records: List[Dict[str, Any]] = []
    for outer_test_fold in folds:
        development_folds = [fold for fold in folds if fold != outer_test_fold]
        rankers: Dict[str, Dict[str, Any]] = {
            "fixed_l28_ridge_alpha_1": {
                "layer": 28,
                "config": {"classifier": "ridge", "alpha": 1.0},
                "source_selection": context["fixed_baseline_source"],
            },
            "id_selected": selections[(outer_test_fold, "id_selected")],
            "mixed_selected": selections[(outer_test_fold, "mixed_selected")],
        }
        oof_cache: Dict[str, Dict[str, Any]] = {}
        refit_cache: Dict[str, Any] = {}
        for ranker_protocol in RANKER_PROTOCOLS:
            selected = rankers[ranker_protocol]
            layer = int(selected["layer"])
            config = dict(selected["config"])
            config_key = canonical_json_sha256({"layer": layer, "config": config})
            if config_key not in oof_cache:
                oof_cache[config_key] = cross_fitted_development_scores(
                    activations=activations,
                    layer_positions=layer_positions,
                    rows=rows,
                    folds=folds,
                    outer_test_fold=outer_test_fold,
                    layer=layer,
                    config=config,
                    target=target,
                    positive_label=positive_label,
                    seed=seed,
                )
            cross_fitted = oof_cache[config_key]
            id_scores = np.asarray(
                [float(row["score"]) for row in cross_fitted["id_rows"]], dtype=np.float64
            )
            id_y = binary_labels(
                [row["y_true"] for row in cross_fitted["id_rows"]], positive_label
            )
            mixed_scores = np.asarray(
                [float(row["score"]) for row in cross_fitted["mixed_rows"]], dtype=np.float64
            )
            mixed_y = binary_labels(
                [row["y_true"] for row in cross_fitted["mixed_rows"]], positive_label
            )
            operating_points = fit_operating_points(
                id_scores=id_scores,
                id_y=id_y,
                mixed_scores=mixed_scores,
                mixed_y=mixed_y,
                seed=seed + outer_test_fold * 10,
            )
            if config_key not in refit_cache:
                train_indices = indices_for_template_folds(
                    rows,
                    template_id="claim_plain",
                    folds=development_folds,
                )
                y_train = labels_for(rows, train_indices, target)
                model = build_classifier(config, seed + outer_test_fold)
                model.fit(activations[train_indices, layer_positions[layer], :], y_train)
                refit_cache[config_key] = model
            model = refit_cache[config_key]
            selection_record = {
                "model_id": resolved_model_id,
                "outer_test_fold": int(outer_test_fold),
                "ranker_protocol": ranker_protocol,
                "layer": layer,
                "config": config,
                "development_folds": development_folds,
                "outer_test_fold_in_development": False,
                "source_selection": selected["source_selection"],
            }
            selection_records.append(selection_record)
            evaluations: List[Dict[str, Any]] = []
            for template in templates:
                eval_indices = indices_for_template_folds(
                    rows,
                    template_id=template,
                    folds=[outer_test_fold],
                )
                if not len(eval_indices):
                    raise ValueError(
                        "Empty outer evaluation slice for "
                        f"fold={outer_test_fold}, template={template}"
                    )
                y_eval = binary_labels(labels_for(rows, eval_indices, target), positive_label)
                raw_scores = decision_scores(
                    model,
                    activations[eval_indices, layer_positions[layer], :],
                    positive_label,
                )
                for operating_point in operating_points:
                    probabilities = (
                        operating_point.predict_probability(raw_scores)
                        if operating_point.probability_metrics_applicable
                        else None
                    )
                    metrics = evaluation_metrics(
                        y_true=y_eval,
                        raw_scores=raw_scores,
                        probabilities=probabilities,
                        predictions=(
                            None
                            if operating_point.probability_metrics_applicable
                            else operating_point.predict_positive(raw_scores)
                        ),
                        ece_bins=ece_bins,
                        seed=seed + outer_test_fold,
                    )
                    row = {
                        "model_id": resolved_model_id,
                        "outer_test_fold": int(outer_test_fold),
                        "ranker_protocol": ranker_protocol,
                        "operating_point": operating_point.method,
                        "development_source": operating_point.development_source,
                        "eval_template": template,
                        "layer": layer,
                        "config": config,
                        "probability_slope": operating_point.slope,
                        "probability_intercept": operating_point.intercept,
                        "probability_metrics_applicable": (
                            operating_point.probability_metrics_applicable
                        ),
                        "raw_score_threshold": operating_point.raw_score_threshold,
                        "operating_point_does_not_change_raw_ranking": True,
                        **metrics,
                    }
                    evaluations.append(row)
                    metric_rows.append(row)
            fold_results.append(
                {
                    **selection_record,
                    "oof_protocol": {
                        "development_folds": development_folds,
                        "oof_records": cross_fitted["oof_records"],
                        "id_oof_n": int(len(id_scores)),
                        "mixed_paired_oof_n": int(len(mixed_scores)),
                        "mixed_pair_count": int(len(mixed_scores) // 2),
                    },
                    "operating_points": [point.record() for point in operating_points],
                    "evaluations": evaluations,
                }
            )

    selection_sha256 = canonical_json_sha256(selection_records)
    provenance = {
        "nested_result": str(nested_result_path),
        "nested_result_sha256": nested_sha256,
        "nested_result_canonical_sha256": canonical_json_sha256(nested_result),
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "activations": str(activations_path),
        "activations_sha256": activations_sha256,
        "nested_expected_manifest_sha256": expected_manifest,
        "nested_expected_activations_sha256": expected_activations,
        "manifest_integrity": manifest_integrity,
        "selected_config_mapping_sha256": selection_sha256,
    }
    audit_fingerprint = canonical_json_sha256(
        {
            "protocol": context["audit_protocol"],
            "audit_context": audit_context,
            "implementation": CALIBRATION_IMPLEMENTATION,
            "model_id": resolved_model_id,
            "folds": folds,
            "templates": templates,
            "seed": int(seed),
            "ece_bins": int(ece_bins),
            "input_hashes": {
                key: value
                for key, value in provenance.items()
                if key.endswith("sha256")
            },
        }
    )
    return {
        "audit_protocol": context["audit_protocol"],
        "audit_context": {
            "name": audit_context,
            "audit_phase": context["audit_phase"],
            "selected_rankers_phase": context["selected_rankers_phase"],
            "selected_rankers_protocol": context["selected_rankers_protocol"],
            "description": context["description"],
        },
        "audit_fingerprint": audit_fingerprint,
        "calibration_implementation": CALIBRATION_IMPLEMENTATION,
        "model_id": resolved_model_id,
        "folds": folds,
        "templates": templates,
        "target": target,
        "positive_label": positive_label,
        "seed": int(seed),
        "ece_bins": int(ece_bins),
        "ranker_protocols": list(RANKER_PROTOCOLS),
        "operating_point_methods": [
            "native_zero",
            "balanced_threshold_id",
            "balanced_threshold_mixed",
            "intercept_only_id",
            "platt_id",
            "isotonic_id",
            "intercept_only_mixed",
            "platt_mixed",
            "isotonic_mixed",
        ],
        "provenance": provenance,
        "selection_records": selection_records,
        "fold_results": fold_results,
        "aggregate_metrics": aggregate_fold_metrics(metric_rows),
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    provenance = result["provenance"]
    context_name = str(result.get("audit_context", {}).get("name", DEFAULT_AUDIT_CONTEXT))
    context = AUDIT_CONTEXTS[context_name]
    lines = [
        f"# {context['report_title']}",
        "",
        (
            f"Each outer fold freezes its {context['selected_rankers_label']} selected "
            "ranker, builds calibration data with"
        ),
        "four-fold OOF scoring inside the four development folds, and accesses the outer test",
        "fold only after every operating point is frozen. AUROC and AUPRC always use the raw",
        "ranker score; operating-point methods therefore do not alter reported ranking.",
        "",
        "## Provenance",
        "",
        f"- Model: `{result['model_id']}`",
        f"- Audit context: {context['description']}",
        f"- Selected-ranker result: `{provenance['nested_result']}`",
        f"- Nested result SHA-256: `{provenance['nested_result_sha256']}`",
        f"- Manifest SHA-256: `{provenance['manifest_sha256']}`",
        f"- Activation SHA-256: `{provenance['activations_sha256']}`",
        f"- Selected-config mapping SHA-256: `{provenance['selected_config_mapping_sha256']}`",
        f"- Audit fingerprint: `{result['audit_fingerprint']}`",
        "",
        "## Aggregate Outer-Fold Metrics",
        "",
        (
            "| ranker | operating point | template | n | acc | BAcc | AUROC | AUPRC | "
            "Brier | ECE | pred+ | FPR | FNR | cal slope | cal intercept |"
        ),
        (
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: | ---: |"
        ),
    ]
    for row in result["aggregate_metrics"]:
        lines.append(
            f"| {row['ranker_protocol']} | {row['operating_point']} | "
            f"{row['eval_template']} | {row['n']} | {_fmt(row['accuracy'])} | "
            f"{_fmt(row['balanced_accuracy'])} | {_fmt(row['auroc'])} | "
            f"{_fmt(row['auprc'])} | {_fmt(row['brier'])} | {_fmt(row['ece'])} | "
            f"{_fmt(row['predicted_positive_rate'])} | {_fmt(row['false_positive_rate'])} | "
            f"{_fmt(row['false_negative_rate'])} | {_fmt(row['calibration_slope'])} | "
            f"{_fmt(row['calibration_intercept'])} |"
        )
    lines.extend(
        [
            "",
            "## Probability Definitions",
            "",
            "- `native_zero` and balanced-threshold methods are threshold-only; they do not",
            "  define calibrated probabilities, so Brier, ECE, and calibration diagnostics",
            "  are n/a.",
            "- Intercept-only: `p = sigmoid(raw_score + b)`; slope is fixed at 1 and `b` is",
            "  the development OOF Bernoulli MLE, so mean fitted probability equals prevalence.",
            "- Platt: `p = sigmoid(a * raw_score + b)` fitted on development OOF data.",
            "- Isotonic: monotone development OOF fit with out-of-range clipping.",
            "- ID methods use claim_plain OOF rows. Mixed methods use paired claim_plain and",
            "  fact_check OOF rows with equal template weight.",
            "",
            "All raw-score thresholds are fold-specific and are not pooled across fitted probes.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nested-result", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--activations", required=True)
    parser.add_argument("--model-id")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument("--ece-bins", type=int, default=10)
    parser.add_argument(
        "--audit-context",
        choices=sorted(AUDIT_CONTEXTS),
        default=DEFAULT_AUDIT_CONTEXT,
        help="Bind audit/report provenance to the selected-ranker protocol.",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_fever_nested_calibration_audit(
        nested_result_path=Path(args.nested_result),
        manifest_path=Path(args.manifest),
        activations_path=Path(args.activations),
        model_id=args.model_id,
        seed=args.seed,
        ece_bins=args.ece_bins,
        audit_context=args.audit_context,
    )
    write_json(result, Path(args.output_json))
    write_markdown_report(result, Path(args.report_md))
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
