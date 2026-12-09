"""Audit numerical stability of selected Phase 38 FEVER configurations."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import LinAlgWarning
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from probe_hygiene.fever_nested_selection import write_json
from probe_hygiene.probe import labels_for, read_jsonl
from probe_hygiene.robustness_controls import (
    DifferenceOfMeansClassifier,
    build_classifier,
)
from probe_hygiene.validated_config_audit import indices_for_template_folds

AUDITED_WARNING_TYPES = (ConvergenceWarning, LinAlgWarning)
REQUIRED_GATE_FIELDS = (
    "canonical_reproduced",
    "robust_refits_warning_free",
    "robust_sensitivity_stable",
)


def load_replay_activations(path: Path) -> Tuple[np.ndarray, List[int]]:
    arrays = np.load(path)
    return (
        arrays["activations"].astype(np.float32),
        [int(item) for item in arrays["layers"].tolist()],
    )


def warning_records(records: Sequence[warnings.WarningMessage]) -> List[Dict[str, str]]:
    return [
        {
            "category": item.category.__name__,
            "message": str(item.message),
        }
        for item in records
        if issubclass(item.category, AUDITED_WARNING_TYPES)
    ]


def fit_with_warnings(model: Any, x_train: np.ndarray, y_train: np.ndarray) -> List[Dict[str, str]]:
    with warnings.catch_warnings(record=True) as caught:
        for warning_type in AUDITED_WARNING_TYPES:
            warnings.simplefilter("always", warning_type)
        model.fit(x_train, y_train)
    return warning_records(caught)


def robust_classifier(config: Mapping[str, Any], seed: int) -> Any:
    classifier = str(config["classifier"])
    if classifier == "ridge":
        estimator = RidgeClassifier(
            alpha=float(config["alpha"]),
            class_weight="balanced",
            solver="lsqr",
            tol=1e-7,
        )
    elif classifier == "logistic":
        estimator = LogisticRegression(
            C=float(config["C"]),
            class_weight="balanced",
            max_iter=50_000,
            random_state=seed,
            solver="lbfgs",
            tol=1e-6,
        )
    elif classifier == "linearsvc":
        estimator = LinearSVC(
            C=float(config["C"]),
            class_weight="balanced",
            max_iter=50_000,
            random_state=seed,
            dual="auto",
            tol=1e-5,
        )
    elif classifier == "difference_of_means":
        estimator = DifferenceOfMeansClassifier()
    elif classifier == "lda":
        estimator = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    else:
        raise ValueError(f"Unknown classifier: {classifier}")
    return make_pipeline(StandardScaler(), estimator)


def canonical_prediction_map(
    predictions: Sequence[Mapping[str, Any]],
) -> Dict[Tuple[str, str, str, int, str, str], str]:
    output: Dict[Tuple[str, str, str, int, str, str], str] = {}
    for row in predictions:
        key = (
            str(row["model_id"]),
            str(row["run_id"]),
            str(row["selection_protocol"]),
            int(row["outer_test_fold"]),
            str(row["eval_template"]),
            str(row["semantic_id"]),
        )
        if key in output:
            raise ValueError(f"Duplicate canonical prediction: {key}")
        output[key] = str(row["y_pred"])
    return output


def prediction_reproduction_summary(
    *,
    predicted: np.ndarray,
    canonical: np.ndarray,
    semantic_ids: Sequence[str],
    sample_limit: int = 20,
) -> Dict[str, Any]:
    """Summarize exact canonical replay without hiding sparse boundary mismatches."""
    predicted_str = np.asarray(predicted).astype(str)
    canonical_str = np.asarray(canonical).astype(str)
    if predicted_str.shape != canonical_str.shape:
        raise ValueError("Predicted and canonical arrays must have the same shape")
    mismatch_mask = predicted_str != canonical_str
    mismatch_indices = np.flatnonzero(mismatch_mask)
    mismatch_count = int(len(mismatch_indices))
    n = int(len(predicted_str))
    return {
        "canonical_reproduced": mismatch_count == 0,
        "canonical_mismatch_count": mismatch_count,
        "canonical_mismatch_rate": float(mismatch_count / n) if n else 0.0,
        "canonical_mismatch_semantic_ids": [
            str(semantic_ids[int(index)]) for index in mismatch_indices[:sample_limit]
        ],
        "canonical_mismatch_sample_truncated": mismatch_count > sample_limit,
    }


def aggregate_reproduction_summary(audits: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    template_rows = [template for audit in audits for template in audit["templates"]]
    mismatch_count = sum(int(row["canonical_mismatch_count"]) for row in template_rows)
    evaluation_count = sum(int(row["n"]) for row in template_rows)
    failed_template_count = sum(not bool(row["canonical_reproduced"]) for row in template_rows)
    return {
        "mismatch_count": mismatch_count,
        "evaluation_count": evaluation_count,
        "mismatch_rate": (float(mismatch_count / evaluation_count) if evaluation_count else 0.0),
        "failed_template_count": int(failed_template_count),
        "template_count": int(len(template_rows)),
    }


def audit_selected_configuration(
    *,
    model_id: str,
    selection: Mapping[str, Any],
    activations: np.ndarray,
    layer_positions: Mapping[int, int],
    rows: Sequence[Mapping[str, Any]],
    templates: Sequence[str],
    train_template: str,
    target: str,
    seed: int,
    canonical: Mapping[Tuple[str, str, str, int, str, str], str],
    canonical_solver_mode: str = "canonical",
) -> Dict[str, Any]:
    run_id = str(selection["run_id"])
    protocol = str(selection["selection_protocol"])
    test_fold = int(selection["outer_test_fold"])
    refit_folds = [int(item) for item in selection["refit_folds"]]
    layer = int(selection["layer"])
    config = dict(selection["config"])
    train_indices = indices_for_template_folds(
        rows,
        template_id=train_template,
        folds=refit_folds,
    )
    # Match fever_nested_selection.build_model_audit, which casts loaded activation
    # arrays to float32 before every candidate fit and outer refit.
    x_train = activations[train_indices, layer_positions[layer], :]
    y_train = labels_for(rows, train_indices, target)
    if canonical_solver_mode == "canonical":
        original = build_classifier(config, seed + test_fold)
    elif canonical_solver_mode == "robust":
        original = robust_classifier(config, seed + test_fold)
    else:
        raise ValueError(f"Unknown canonical solver mode: {canonical_solver_mode}")
    original_warnings = fit_with_warnings(original, x_train, y_train)
    robust = robust_classifier(config, seed + test_fold)
    robust_warnings = fit_with_warnings(robust, x_train, y_train)
    template_rows: List[Dict[str, Any]] = []
    canonical_reproduced = True
    stable = True
    for template in templates:
        indices = indices_for_template_folds(rows, template_id=template, folds=[test_fold])
        x_eval = activations[indices, layer_positions[layer], :]
        y_true = labels_for(rows, indices, target)
        original_pred = np.asarray(original.predict(x_eval))
        robust_pred = np.asarray(robust.predict(x_eval))
        canonical_pred = np.asarray(
            [
                canonical[
                    (
                        model_id,
                        run_id,
                        protocol,
                        test_fold,
                        template,
                        str(rows[int(i)]["semantic_id"]),
                    )
                ]
                for i in indices
            ]
        )
        semantic_ids = [str(rows[int(index)]["semantic_id"]) for index in indices]
        reproduction = prediction_reproduction_summary(
            predicted=original_pred,
            canonical=canonical_pred,
            semantic_ids=semantic_ids,
        )
        agreement = float(np.mean(original_pred == robust_pred))
        original_accuracy = float(np.mean(original_pred == y_true))
        robust_accuracy = float(np.mean(robust_pred == y_true))
        canonical_reproduced = canonical_reproduced and bool(reproduction["canonical_reproduced"])
        stable = stable and agreement >= 0.99 and abs(robust_accuracy - original_accuracy) <= 0.01
        template_rows.append(
            {
                "eval_template": template,
                "n": int(len(indices)),
                **reproduction,
                "original_accuracy": original_accuracy,
                "robust_accuracy": robust_accuracy,
                "robust_minus_original_accuracy": robust_accuracy - original_accuracy,
                "prediction_agreement": agreement,
            }
        )
    return {
        "model_id": model_id,
        "run_id": run_id,
        "selection_protocol": protocol,
        "outer_test_fold": test_fold,
        "refit_folds": refit_folds,
        "layer": layer,
        "config": config,
        "original_fit_warnings": original_warnings,
        "robust_fit_warnings": robust_warnings,
        "canonical_reproduced": canonical_reproduced,
        "robust_sensitivity_stable": stable,
        "templates": template_rows,
    }


def build_convergence_audit(
    *,
    config_path: Path,
    nested_result_path: Path,
    predictions_path: Path,
    base_dir: Path,
    protocol: str = "phase38_selected_configuration_convergence_v2",
) -> Dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    nested = json.loads(nested_result_path.read_text(encoding="utf-8"))
    predictions = read_jsonl(predictions_path)
    canonical = canonical_prediction_map(predictions)
    model_specs = {str(item["model_id"]): item for item in config["models"]}
    canonical_solver_mode = str(config.get("solver_mode", "canonical"))
    audits: List[Dict[str, Any]] = []
    for model in nested["models"]:
        model_id = str(model["model_id"])
        spec = model_specs[model_id]
        activations, layers = load_replay_activations(
            base_dir / str(spec["activations"])
        )
        layer_positions = {layer: position for position, layer in enumerate(layers)}
        rows = read_jsonl(base_dir / str(spec["metadata"]))
        for selection in model["selections"]:
            audits.append(
                audit_selected_configuration(
                    model_id=model_id,
                    selection=selection,
                    activations=activations,
                    layer_positions=layer_positions,
                    rows=rows,
                    templates=[str(item) for item in config["templates"]],
                    train_template=str(config["templates"][0]),
                    target=str(config["target"]),
                    seed=int(config["seed"]),
                    canonical=canonical,
                    canonical_solver_mode=canonical_solver_mode,
                )
            )
    return {
        "protocol": str(protocol),
        "config": str(config_path),
        "nested_result": str(nested_result_path),
        "predictions": str(predictions_path),
        "canonical_solver_mode": canonical_solver_mode,
        "robust_refit": {
            "ridge": "lsqr solver, tol=1e-7",
            "logistic": "lbfgs, max_iter=50000, tol=1e-6",
            "linearsvc": "dual=auto, max_iter=50000, tol=1e-5",
        },
        "acceptance_gate": {
            "canonical_reproduced": all(row["canonical_reproduced"] for row in audits),
            "robust_refits_warning_free": all(not row["robust_fit_warnings"] for row in audits),
            "robust_sensitivity_stable": all(row["robust_sensitivity_stable"] for row in audits),
        },
        "canonical_reproduction": aggregate_reproduction_summary(audits),
        "audits": audits,
    }


def acceptance_gate_passes(result: Mapping[str, Any]) -> bool:
    gate = result["acceptance_gate"]
    return all(bool(gate[field]) for field in REQUIRED_GATE_FIELDS)


def write_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    gate = result["acceptance_gate"]
    reproduction = result["canonical_reproduction"]
    lines = [
        "# Selected-Configuration Convergence Audit",
        "",
        f"- Canonical predictions reproduced: `{gate['canonical_reproduced']}`.",
        (
            "- Canonical mismatches: "
            f"`{reproduction['mismatch_count']}/{reproduction['evaluation_count']}` "
            f"across `{reproduction['failed_template_count']}` template-fold slices."
        ),
        f"- Robust refits warning-free: `{gate['robust_refits_warning_free']}`.",
        f"- Robust-solver sensitivity stable: `{gate['robust_sensitivity_stable']}`.",
        "",
        "Stability requires at least 0.99 prediction agreement and no more than 0.01",
        "absolute accuracy change per template. This audits selected configurations;",
        "candidate-grid warnings remain part of the reproducibility record.",
        "",
        (
            "| model | run | protocol | fold | layer/config | original warnings | "
            "canonical mismatches | robust warnings | stable |"
        ),
        "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- |",
    ]
    for row in result["audits"]:
        mismatch_count = sum(
            int(template["canonical_mismatch_count"]) for template in row["templates"]
        )
        lines.append(
            f"| {row['model_id']} | {row['run_id']} | {row['selection_protocol']} | "
            f"{row['outer_test_fold']} | L{row['layer']} "
            f"`{json.dumps(row['config'], sort_keys=True)}` | "
            f"{len(row['original_fit_warnings'])} | {mismatch_count} | "
            f"{len(row['robust_fit_warnings'])} | "
            f"{row['robust_sensitivity_stable']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--nested-result", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    parser.add_argument(
        "--protocol",
        default="phase38_selected_configuration_convergence_v2",
    )
    parser.add_argument(
        "--require-stable",
        action="store_true",
        help="Exit nonzero after writing outputs when any acceptance gate fails.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_convergence_audit(
        config_path=Path(args.config),
        nested_result_path=Path(args.nested_result),
        predictions_path=Path(args.predictions),
        base_dir=Path(args.base_dir),
        protocol=args.protocol,
    )
    write_json(result, Path(args.output_json))
    write_report(result, Path(args.report_md))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    if args.require_stable and not acceptance_gate_passes(result):
        failed = [field for field in REQUIRED_GATE_FIELDS if not result["acceptance_gate"][field]]
        raise SystemExit(f"Selected-configuration convergence gate failed: {failed}")


if __name__ == "__main__":
    main()
