"""Audit numerical stability of selected Phase 38 factorial configurations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from probe_hygiene.activations import sha256_file
from probe_hygiene.fever_convergence_audit import (
    REQUIRED_GATE_FIELDS,
    acceptance_gate_passes,
    aggregate_reproduction_summary,
    canonical_prediction_map,
    fit_with_warnings,
    prediction_reproduction_summary,
    robust_classifier,
)
from probe_hygiene.fever_factorial_audit import (
    load_factorial_activations,
    read_json,
    resolve_path,
)
from probe_hygiene.fever_nested_selection import write_json
from probe_hygiene.probe import labels_for, read_jsonl
from probe_hygiene.robustness_controls import build_classifier
from probe_hygiene.validated_config_audit import indices_for_template_folds


def audit_factorial_selected_configuration(
    *,
    model_id: str,
    selection: Mapping[str, Any],
    activations: np.ndarray,
    representation_positions: Mapping[str, int],
    layer_positions: Mapping[int, int],
    rows: Sequence[Mapping[str, Any]],
    templates: Sequence[str],
    train_template: str,
    target: str,
    seed: int,
    canonical: Mapping[Tuple[str, str, str, int, str, str], str],
) -> Dict[str, Any]:
    run_id = str(selection["run_id"])
    protocol = str(selection["selection_protocol"])
    test_fold = int(selection["outer_test_fold"])
    refit_folds = [int(item) for item in selection["refit_folds"]]
    representation = str(selection["representation"])
    layer = int(selection["layer"])
    classifier_config = dict(selection["config"])
    train_indices = indices_for_template_folds(
        rows,
        template_id=train_template,
        folds=refit_folds,
    )
    x_train = np.asarray(
        activations[
            train_indices,
            representation_positions[representation],
            layer_positions[layer],
            :,
        ],
        dtype=np.float32,
    )
    y_train = labels_for(rows, train_indices, target)
    original = build_classifier(classifier_config, seed + test_fold)
    original_warnings = fit_with_warnings(original, x_train, y_train)
    robust = robust_classifier(classifier_config, seed + test_fold)
    robust_warnings = fit_with_warnings(robust, x_train, y_train)
    template_rows: List[Dict[str, Any]] = []
    canonical_reproduced = True
    stable = True
    for template in templates:
        indices = indices_for_template_folds(rows, template_id=template, folds=[test_fold])
        x_eval = np.asarray(
            activations[
                indices,
                representation_positions[representation],
                layer_positions[layer],
                :,
            ],
            dtype=np.float32,
        )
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
                        str(rows[int(index)]["semantic_id"]),
                    )
                ]
                for index in indices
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
        "representation": representation,
        "layer": layer,
        "config": classifier_config,
        "original_fit_warnings": original_warnings,
        "robust_fit_warnings": robust_warnings,
        "canonical_reproduced": canonical_reproduced,
        "robust_sensitivity_stable": stable,
        "templates": template_rows,
    }


def build_factorial_convergence_audit(
    *,
    config_path: Path,
    factorial_result_path: Path,
    predictions_path: Path,
    base_dir: Path,
) -> Dict[str, Any]:
    config = read_json(config_path)
    factorial_result = read_json(factorial_result_path)
    predictions = read_jsonl(predictions_path)
    canonical = canonical_prediction_map(predictions)
    manifest_path = resolve_path(base_dir, str(config["template_manifest"]))
    manifest_sha256 = sha256_file(manifest_path)
    if str(factorial_result.get("template_manifest_sha256")) != manifest_sha256:
        raise ValueError("Factorial result manifest hash does not match the frozen manifest")
    rows = read_jsonl(manifest_path)
    model_specs = {str(item["model_id"]): item for item in config["models"]}
    templates = sorted(str(item) for item in factorial_result["templates"])
    audits: List[Dict[str, Any]] = []
    for model in factorial_result["models"]:
        model_id = str(model["model_id"])
        spec = model_specs[model_id]
        activations, representation_positions, layer_positions, _, _ = load_factorial_activations(
            model_spec=spec,
            base_dir=base_dir,
            expected_rows=len(rows),
            expected_manifest_sha256=manifest_sha256,
        )
        for selection in model["selections"]:
            audits.append(
                audit_factorial_selected_configuration(
                    model_id=model_id,
                    selection=selection,
                    activations=activations,
                    representation_positions=representation_positions,
                    layer_positions=layer_positions,
                    rows=rows,
                    templates=templates,
                    train_template=str(config["id_template"]),
                    target=str(config["target"]),
                    seed=int(config["seed"]),
                    canonical=canonical,
                )
            )
    return {
        "protocol": "phase38_factorial_selected_configuration_convergence_v2",
        "config": str(config_path),
        "factorial_result": str(factorial_result_path),
        "predictions": str(predictions_path),
        "template_manifest_sha256": manifest_sha256,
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


def write_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    gate = result["acceptance_gate"]
    reproduction = result["canonical_reproduction"]
    lines = [
        "# Phase 38 Factorial Selected-Configuration Convergence Audit",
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
        "absolute accuracy change per template.",
        "",
        (
            "| model | run | protocol | fold | representation | layer/config | "
            "original warnings | canonical mismatches | robust warnings | stable |"
        ),
        "| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in result["audits"]:
        mismatch_count = sum(
            int(template["canonical_mismatch_count"]) for template in row["templates"]
        )
        lines.append(
            f"| {row['model_id']} | {row['run_id']} | {row['selection_protocol']} | "
            f"{row['outer_test_fold']} | {row['representation']} | L{row['layer']} "
            f"`{json.dumps(row['config'], sort_keys=True)}` | "
            f"{len(row['original_fit_warnings'])} | {mismatch_count} | "
            f"{len(row['robust_fit_warnings'])} | "
            f"{row['robust_sensitivity_stable']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--factorial-result", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    parser.add_argument("--require-stable", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_factorial_convergence_audit(
        config_path=Path(args.config),
        factorial_result_path=Path(args.factorial_result),
        predictions_path=Path(args.predictions),
        base_dir=Path(args.base_dir),
    )
    write_json(result, Path(args.output_json))
    write_report(result, Path(args.report_md))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    if args.require_stable and not acceptance_gate_passes(result):
        failed = [field for field in REQUIRED_GATE_FIELDS if not result["acceptance_gate"][field]]
        raise SystemExit(f"Factorial selected-configuration convergence gate failed: {failed}")


if __name__ == "__main__":
    main()
