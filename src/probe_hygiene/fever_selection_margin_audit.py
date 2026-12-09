"""Post-audit selection-margin sensitivity for Phase 57 FEVER winners."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from probe_hygiene.fever_nested_selection import bootstrap_mean_ci_chunked, write_json
from probe_hygiene.prediction_significance import exact_two_sided_sign_p, mcnemar_chi2_p

AUDIT_PROTOCOL = "phase58_fever_selection_margin_sensitivity_v1"
DEFAULT_EPSILONS_PP = (0.0, 0.1, 0.2, 0.5, 1.0, 1.1, 1.5, 2.0)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_prediction_rows(path: Path) -> list[Dict[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else Path.open
    kwargs = {"encoding": "utf-8"}
    if path.name.endswith(".gz"):
        handle = opener(path, "rt", **kwargs)
    else:
        handle = opener(path, "r", **kwargs)
    rows = []
    with handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
    return rows


def config_identity(row: Mapping[str, Any]) -> Tuple[int, str]:
    return int(row["layer"]), json.dumps(row["config"], sort_keys=True)


def selected_rows(model: Mapping[str, Any]) -> Dict[Tuple[int, str], Mapping[str, Any]]:
    rows: Dict[Tuple[int, str], Mapping[str, Any]] = {}
    for row in model.get("selections", []):
        if str(row.get("run_id")) != "nested":
            continue
        protocol = str(row.get("selection_protocol"))
        if protocol not in {"id_selected", "mixed_selected"}:
            continue
        key = int(row["outer_test_fold"]), protocol
        if key in rows:
            raise ValueError(f"Duplicate selected row for {key}")
        rows[key] = row
    return rows


def candidate_lookup(summary: Mapping[str, Any]) -> Dict[Tuple[int, str], Mapping[str, Any]]:
    output: Dict[Tuple[int, str], Mapping[str, Any]] = {}
    for row in summary.get("candidates", []):
        key = config_identity(row)
        if key in output:
            raise ValueError(f"Duplicate candidate identity: {key}")
        output[key] = row
    return output


def fold_margin_records(model: Mapping[str, Any]) -> list[Dict[str, Any]]:
    selections = selected_rows(model)
    summaries = {
        int(row["outer_test_fold"]): row for row in model.get("candidate_summaries", [])
    }
    folds = sorted({fold for fold, _protocol in selections})
    if set(summaries) != set(folds):
        raise ValueError("Candidate summaries and selected folds do not match")
    records = []
    for fold in folds:
        id_selection = selections[(fold, "id_selected")]
        mixed_selection = selections[(fold, "mixed_selected")]
        candidates = candidate_lookup(summaries[fold])
        id_candidate = candidates[config_identity(id_selection)]
        mixed_candidate = candidates[config_identity(mixed_selection)]
        id_id = float(id_candidate["id_validation_accuracy"])
        id_shift = float(id_candidate["cf_validation_accuracy"])
        mixed_id = float(mixed_candidate["id_validation_accuracy"])
        mixed_shift = float(mixed_candidate["cf_validation_accuracy"])
        records.append(
            {
                "outer_test_fold": fold,
                "id_layer": int(id_selection["layer"]),
                "id_config": dict(id_selection["config"]),
                "mixed_layer": int(mixed_selection["layer"]),
                "mixed_config": dict(mixed_selection["config"]),
                "configurations_differ": config_identity(id_selection)
                != config_identity(mixed_selection),
                "id_validation_worst": min(id_id, id_shift),
                "mixed_validation_worst": min(mixed_id, mixed_shift),
                "mixed_minus_id_worst_pp": 100.0
                * (min(mixed_id, mixed_shift) - min(id_id, id_shift)),
                "mixed_minus_id_mean_pp": 100.0
                * (((mixed_id + mixed_shift) / 2.0) - ((id_id + id_shift) / 2.0)),
                "mixed_minus_id_id_pp": 100.0 * (mixed_id - id_id),
            }
        )
    return records


def prediction_index(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[Tuple[str, int, str, str, str], Mapping[str, Any]]:
    output: Dict[Tuple[str, int, str, str, str], Mapping[str, Any]] = {}
    for row in rows:
        if str(row.get("run_id")) != "nested":
            continue
        protocol = str(row.get("selection_protocol"))
        if protocol not in {"id_selected", "mixed_selected"}:
            continue
        key = (
            str(row["model_id"]),
            int(row["outer_test_fold"]),
            protocol,
            str(row["eval_template"]),
            str(row["semantic_id"]),
        )
        if key in output:
            raise ValueError(f"Duplicate prediction row: {key}")
        output[key] = row
    return output


def _fold_metrics(rows: Sequence[Mapping[str, Any]], positive_label: str) -> Dict[str, Any]:
    y_true = np.asarray([str(row["y_true"]) for row in rows])
    y_pred = np.asarray([str(row["y_pred"]) for row in rows])
    scores = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    binary_true = (y_true == str(positive_label)).astype(np.int64)
    return {
        "n": int(len(rows)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "auroc": float(roc_auc_score(binary_true, scores)),
        "predicted_positive_rate": float(np.mean(y_pred == str(positive_label))),
    }


def _aggregate_metrics(
    selected: Sequence[Mapping[str, Any]],
    baseline: Sequence[Mapping[str, Any]],
    *,
    positive_label: str,
    bootstrap_samples: int,
    seed: int,
) -> Dict[str, Any]:
    selected_by_id = {str(row["semantic_id"]): row for row in selected}
    baseline_by_id = {str(row["semantic_id"]): row for row in baseline}
    if len(selected_by_id) != len(selected) or len(baseline_by_id) != len(baseline):
        raise ValueError("Aggregate rows must have unique semantic_id values")
    if set(selected_by_id) != set(baseline_by_id):
        raise ValueError("Selected and ID baseline rows are not paired")
    semantic_ids = sorted(selected_by_id)
    selected_rows_ordered = [selected_by_id[item] for item in semantic_ids]
    baseline_rows_ordered = [baseline_by_id[item] for item in semantic_ids]
    if any(
        str(left["y_true"]) != str(right["y_true"])
        for left, right in zip(selected_rows_ordered, baseline_rows_ordered)
    ):
        raise ValueError("Selected and ID baseline targets disagree")
    fold_values = []
    for fold in sorted({int(row["outer_test_fold"]) for row in selected_rows_ordered}):
        fold_rows = [
            row for row in selected_rows_ordered if int(row["outer_test_fold"]) == fold
        ]
        fold_values.append((fold, _fold_metrics(fold_rows, positive_label)))
    total_n = sum(row["n"] for _fold, row in fold_values)
    selected_correct = np.asarray(
        [str(row["y_true"]) == str(row["y_pred"]) for row in selected_rows_ordered],
        dtype=bool,
    )
    baseline_correct = np.asarray(
        [str(row["y_true"]) == str(row["y_pred"]) for row in baseline_rows_ordered],
        dtype=bool,
    )
    differences = selected_correct.astype(np.float64) - baseline_correct.astype(np.float64)
    id_only, selected_only, chi2, mcnemar_p = mcnemar_chi2_p(
        baseline_correct, selected_correct
    )
    aggregate = _fold_metrics(selected_rows_ordered, positive_label)
    aggregate["auroc"] = float(
        sum(row["auroc"] * row["n"] for _fold, row in fold_values) / total_n
    )
    aggregate.update(
        {
            "metric_aggregation": (
                "pooled hard metrics; outer-fold-size-weighted AUROC without pooling scores"
            ),
            "accuracy_minus_id": float(np.mean(differences)),
            "accuracy_minus_id_conditional_bootstrap_95": bootstrap_mean_ci_chunked(
                differences,
                samples=bootstrap_samples,
                seed=seed,
            ),
            "id_only_correct": id_only,
            "selected_only_correct": selected_only,
            "paired_exact_sign_p": exact_two_sided_sign_p(id_only, selected_only),
            "mcnemar_chi2_continuity": chi2,
            "mcnemar_chi2_p_approx": mcnemar_p,
        }
    )
    return aggregate


def build_margin_audit(
    *,
    nested_result_path: Path,
    predictions_path: Path,
    epsilons_pp: Sequence[float] = DEFAULT_EPSILONS_PP,
    bootstrap_samples: int = 10_000,
    seed: int = 58,
) -> Dict[str, Any]:
    nested = json.loads(nested_result_path.read_text(encoding="utf-8"))
    protocol = nested.get("nested_selection_protocol", {})
    if str(protocol.get("name")) != "true_inner_4fold_cv":
        raise ValueError("Margin audit requires a true_inner_4fold_cv result")
    prediction_rows = read_prediction_rows(predictions_path)
    indexed = prediction_index(prediction_rows)
    templates = [str(item) for item in nested["templates"]]
    positive_label = str(nested["positive_label"])
    model_results = []
    aggregate_metrics = []
    for model in nested["models"]:
        model_id = str(model["model_id"])
        margins = fold_margin_records(model)
        folds = [int(row["outer_test_fold"]) for row in margins]
        model_results.append({"model_id": model_id, "fold_margins": margins})
        for epsilon_index, epsilon_pp in enumerate(epsilons_pp):
            if float(epsilon_pp) < 0.0:
                raise ValueError("Epsilon values must be nonnegative")
            choices = {
                int(row["outer_test_fold"]): (
                    "mixed_selected"
                    if bool(row["configurations_differ"])
                    and float(row["mixed_minus_id_worst_pp"]) > float(epsilon_pp) + 1e-12
                    else "id_selected"
                )
                for row in margins
            }
            for template_index, template in enumerate(templates):
                selected = []
                baseline = []
                for fold in folds:
                    semantic_ids = sorted(
                        key[4]
                        for key in indexed
                        if key[:4] == (model_id, fold, "id_selected", template)
                    )
                    if not semantic_ids:
                        raise ValueError(
                            f"Missing ID predictions for {model_id}/fold-{fold}/{template}"
                        )
                    for semantic_id in semantic_ids:
                        baseline.append(
                            indexed[(model_id, fold, "id_selected", template, semantic_id)]
                        )
                        selected.append(
                            indexed[(model_id, fold, choices[fold], template, semantic_id)]
                        )
                metrics = _aggregate_metrics(
                    selected,
                    baseline,
                    positive_label=positive_label,
                    bootstrap_samples=bootstrap_samples,
                    seed=seed + epsilon_index * 100 + template_index,
                )
                aggregate_metrics.append(
                    {
                        "model_id": model_id,
                        "epsilon_pp": float(epsilon_pp),
                        "eval_template": template,
                        "mixed_fold_count": sum(
                            protocol_name == "mixed_selected"
                            for protocol_name in choices.values()
                        ),
                        "fold_protocol_choices": {
                            str(fold): choices[fold] for fold in sorted(choices)
                        },
                        **metrics,
                    }
                )
    return {
        "protocol": AUDIT_PROTOCOL,
        "status": "post-audit fixed-epsilon retention sensitivity",
        "interpretation_boundary": (
            "This path is not a preregistered selector and does not estimate algorithm-level "
            "uncertainty. It tests amplification by the exact mixed-vs-ID argmax decision."
        ),
        "nested_result": str(nested_result_path),
        "nested_result_sha256": sha256_file(nested_result_path),
        "predictions": str(predictions_path),
        "predictions_sha256": sha256_file(predictions_path),
        "epsilon_pp": [float(item) for item in epsilons_pp],
        "switch_rule": (
            "use exact mixed winner iff configurations differ and mixed-minus-ID aggregate "
            "worst-environment validation accuracy is strictly greater than epsilon"
        ),
        "bootstrap_samples": int(bootstrap_samples),
        "seed": int(seed),
        "models": model_results,
        "aggregate_metrics": aggregate_metrics,
    }


def write_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# FEVER Selection-Margin Sensitivity",
        "",
        f"Status: **{result['status']}**.",
        "",
        str(result["interpretation_boundary"]),
        "",
        "## Fold Margins",
        "",
        "| model | fold | configurations differ | worst gain (pp) | "
        "mean gain (pp) | ID gain (pp) |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for model in result["models"]:
        for row in model["fold_margins"]:
            lines.append(
                f"| {model['model_id']} | {row['outer_test_fold']} | "
                f"{row['configurations_differ']} | {row['mixed_minus_id_worst_pp']:+.4f} | "
                f"{row['mixed_minus_id_mean_pp']:+.4f} | "
                f"{row['mixed_minus_id_id_pp']:+.4f} |"
            )
    lines.extend(
        [
            "",
            "## Retention Path",
            "",
            "| model | epsilon (pp) | template | mixed folds | BAcc | AUROC | "
            "Pred.+ | delta vs ID (pp) |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in result["aggregate_metrics"]:
        lines.append(
            f"| {row['model_id']} | {row['epsilon_pp']:.1f} | {row['eval_template']} | "
            f"{row['mixed_fold_count']} | {row['balanced_accuracy']:.4f} | "
            f"{row['auroc']:.4f} | {row['predicted_positive_rate']:.4f} | "
            f"{100.0 * row['accuracy_minus_id']:+.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nested-result", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    parser.add_argument("--epsilon-pp", type=float, action="append")
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=58)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_margin_audit(
        nested_result_path=Path(args.nested_result),
        predictions_path=Path(args.predictions),
        epsilons_pp=(args.epsilon_pp or DEFAULT_EPSILONS_PP),
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    write_json(result, Path(args.output_json))
    write_report(result, Path(args.report_md))
    if not args.quiet:
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
