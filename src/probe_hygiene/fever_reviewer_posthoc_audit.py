"""Low-cost post-hoc reviewer audit over canonical Phase 38 FEVER JSON artifacts."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from probe_hygiene.validated_config_audit import (
    config_sort_key,
    select_row,
    selection_score,
)

AUDIT_PROTOCOL = "phase40_fever_reviewer_posthoc_audit_v1"
SCHEMA_VERSION = 1
AGREEMENT_THRESHOLDS = (0.95, 0.975, 0.99, 0.995)
ACCURACY_TOLERANCES = (0.005, 0.01, 0.02)
PAGE_PROTOCOLS = ("id_selected", "mixed_selected")
PAGE_MODELS = ("qwen25_7b", "llama31_8b")
PAGE_FOLDS = (0, 1, 2, 3, 4)
PAGE_TEMPLATES = ("claim_plain", "fact_check", "verification_question")
READOUT_PREFIX = "nested_readout_"
DEFAULT_AGREEMENT_THRESHOLD = 0.99
DEFAULT_ACCURACY_TOLERANCE = 0.01


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def write_json(value: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def _candidate_row(candidate: Mapping[str, Any]) -> Dict[str, Any]:
    required = ("layer", "config", "id_validation_accuracy", "cf_validation_accuracy")
    missing = [field for field in required if field not in candidate]
    if missing:
        raise ValueError(f"Page candidate is missing required fields: {missing}")
    return {
        "layer": int(candidate["layer"]),
        "config": dict(candidate["config"]),
        "metrics": {
            "id_validation": {"accuracy": float(candidate["id_validation_accuracy"])},
            "cf_validation": {"accuracy": float(candidate["cf_validation_accuracy"])},
        },
    }


def _selected_config(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {"layer": int(row["layer"]), "config": dict(row["config"])}


def _selection_key(value: Mapping[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def page_selection_audit(page_result: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Replay page selection exactly and report the objective gap to rank two."""
    output: List[Dict[str, Any]] = []
    models = page_result.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("Page nested JSON has no models")
    for model in models:
        model_id = str(model.get("model_id", ""))
        summaries = model.get("candidate_summaries")
        if not isinstance(summaries, list) or not summaries:
            raise ValueError(f"Page model {model_id!r} has no candidate_summaries")
        canonical = {
            (str(row.get("selection_protocol")), int(row.get("outer_test_fold"))): row
            for row in model.get("selections", [])
            if str(row.get("run_id", "nested")) == "nested"
        }
        for summary in summaries:
            fold = int(summary["outer_test_fold"])
            candidates = [_candidate_row(row) for row in summary.get("candidates", [])]
            if len(candidates) < 2:
                raise ValueError(
                    f"Page model {model_id!r} fold {fold} needs at least two candidates "
                    "for a top-2 gap"
                )
            for protocol in PAGE_PROTOCOLS:
                selected = select_row(candidates, protocol)
                ranked = sorted(
                    candidates,
                    key=lambda row: config_sort_key(row, protocol),
                    reverse=True,
                )
                runner_up = ranked[1]
                score = float(selection_score(selected["metrics"], protocol))
                runner_up_score = float(selection_score(runner_up["metrics"], protocol))
                canonical_row = canonical.get((protocol, fold))
                canonical_matches: Optional[bool] = None
                if canonical_row is not None:
                    canonical_matches = _selected_config(selected) == _selected_config(
                        canonical_row
                    )
                    if not canonical_matches:
                        raise ValueError(
                            f"Replayed selection disagrees with canonical selection for "
                            f"{model_id}/{protocol}/fold-{fold}"
                        )
                output.append(
                    {
                        "model_id": model_id,
                        "selection_protocol": protocol,
                        "outer_test_fold": fold,
                        "selected_config": _selected_config(selected),
                        "selection_score": score,
                        "runner_up_config": _selected_config(runner_up),
                        "runner_up_selection_score": runner_up_score,
                        "top2_gap": score - runner_up_score,
                        "top2_gap_definition": "rank-1 minus rank-2 selection objective",
                        "canonical_selection_matches": canonical_matches,
                    }
                )
    return sorted(
        output,
        key=lambda row: (
            str(row["model_id"]),
            str(row["selection_protocol"]),
            int(row["outer_test_fold"]),
        ),
    )


def selection_stability_summary(
    selection_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[str, str], List[Mapping[str, Any]]] = {}
    for row in selection_rows:
        key = (str(row["model_id"]), str(row["selection_protocol"]))
        groups.setdefault(key, []).append(row)
    output: List[Dict[str, Any]] = []
    for (model_id, protocol), rows in sorted(groups.items()):
        counts = Counter(_selection_key(row["selected_config"]) for row in rows)
        total = sum(counts.values())
        entropy = -sum(
            (count / total) * math.log2(count / total) for count in counts.values() if count
        )
        gaps = [float(row["top2_gap"]) for row in rows]
        output.append(
            {
                "model_id": model_id,
                "selection_protocol": protocol,
                "outer_fold_count": total,
                "selection_entropy_bits": float(entropy),
                "selection_entropy_definition": "Shannon entropy over layer+classifier configs",
                "unique_config_count": len(counts),
                "minimum_top2_gap": min(gaps),
                "median_top2_gap": float(statistics.median(gaps)),
                "selection_frequencies": [
                    {"selected_config": json.loads(key), "fold_count": count}
                    for key, count in sorted(counts.items())
                ],
            }
        )
    return output


def _prediction_rows(page_result: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    rows: List[Mapping[str, Any]] = []
    for field in ("compact_predictions", "predictions"):
        value = page_result.get(field)
        if isinstance(value, list):
            rows.extend(item for item in value if isinstance(item, Mapping))
    for model in page_result.get("models", []):
        for field in ("compact_predictions", "predictions"):
            value = model.get(field)
            if isinstance(value, list):
                rows.extend(item for item in value if isinstance(item, Mapping))
    return rows


def _metrics_from_predictions(
    predictions: Sequence[Mapping[str, Any]], *, positive_label: str, context: str
) -> Dict[str, float]:
    required = ("y_true", "y_pred")
    if not predictions or any(any(field not in row for field in required) for row in predictions):
        raise ValueError(f"{context}: compact predictions lack y_true/y_pred")
    score_field = "score" if all("score" in row for row in predictions) else "decision_score"
    if any(score_field not in row for row in predictions):
        raise ValueError(f"{context}: compact predictions lack score/decision_score for AUROC")
    y_true = np.asarray([str(row["y_true"]) for row in predictions])
    y_pred = np.asarray([str(row["y_pred"]) for row in predictions])
    scores = np.asarray([float(row[score_field]) for row in predictions], dtype=np.float64)
    binary_true = y_true == positive_label
    if len(np.unique(binary_true)) != 2:
        raise ValueError(f"{context}: AUROC requires both labels")
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "auroc": float(roc_auc_score(binary_true.astype(np.int64), scores)),
        "positive_pred_rate": float(np.mean(y_pred == positive_label)),
    }


def _page_metric_index(page_result: Mapping[str, Any]) -> Dict[Tuple[str, int, str, str], Any]:
    index: Dict[Tuple[str, int, str, str], Any] = {}
    fold_rows = [
        row
        for model in page_result.get("models", [])
        for row in model.get("fold_metrics", [])
        if str(row.get("run_id", "nested")) == "nested"
        and str(row.get("selection_protocol")) in PAGE_PROTOCOLS
    ]
    if fold_rows:
        for row in fold_rows:
            key = (
                str(row["model_id"]),
                int(row["outer_test_fold"]),
                str(row["eval_template"]),
                str(row["selection_protocol"]),
            )
            if key in index:
                raise ValueError(f"Duplicate page fold metric row: {key}")
            index[key] = row
        return index

    predictions = _prediction_rows(page_result)
    if not predictions:
        raise ValueError(
            "Page nested JSON cannot support mixed-ID fold metrics: no fold_metrics or "
            "compact predictions were found"
        )
    grouped: Dict[Tuple[str, int, str, str], List[Mapping[str, Any]]] = {}
    for row in predictions:
        if str(row.get("run_id", "nested")) != "nested":
            continue
        protocol = str(row.get("selection_protocol"))
        if protocol not in PAGE_PROTOCOLS:
            continue
        required = ("model_id", "outer_test_fold", "eval_template")
        if any(field not in row for field in required):
            raise ValueError(f"Page compact prediction lacks grouping fields: {required}")
        key = (
            str(row["model_id"]),
            int(row["outer_test_fold"]),
            str(row["eval_template"]),
            protocol,
        )
        grouped.setdefault(key, []).append(row)
    positive_label = str(page_result.get("positive_label", "truthful"))
    for key, rows in grouped.items():
        index[key] = _metrics_from_predictions(
            rows, positive_label=positive_label, context="/".join(map(str, key))
        )
    return index


def page_fold_effect_audit(page_result: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Report mixed-minus-ID fold effects, failing if any required metric is unavailable."""
    index = _page_metric_index(page_result)
    base_keys = sorted({key[:3] for key in index})
    if not base_keys:
        raise ValueError("Page nested JSON yielded no nested ID/mixed metric groups")
    expected_keys = {
        (model_id, fold, template, protocol)
        for model_id in PAGE_MODELS
        for fold in PAGE_FOLDS
        for template in PAGE_TEMPLATES
        for protocol in PAGE_PROTOCOLS
    }
    observed_keys = set(index)
    if observed_keys != expected_keys:
        missing = sorted(expected_keys - observed_keys)
        unexpected = sorted(observed_keys - expected_keys)
        raise ValueError(
            "Page nested JSON does not have exact 2-model x 5-fold x 3-template x "
            f"2-protocol coverage: missing={missing} unexpected={unexpected}"
        )
    fields = ("accuracy", "balanced_accuracy", "auroc", "positive_pred_rate")
    output: List[Dict[str, Any]] = []
    for model_id, fold, template in base_keys:
        protocol_rows: Dict[str, Mapping[str, Any]] = {}
        for protocol in PAGE_PROTOCOLS:
            key = (model_id, fold, template, protocol)
            if key not in index:
                raise ValueError(f"Page nested JSON lacks protocol metric row: {key}")
            protocol_rows[protocol] = index[key]
        missing = [
            f"{protocol}.{field}"
            for protocol, row in protocol_rows.items()
            for field in fields
            if field not in row or row[field] is None
        ]
        if missing:
            raise ValueError(
                f"Page nested JSON lacks required fold metrics for "
                f"{model_id}/fold-{fold}/{template}: {missing}"
            )
        result: Dict[str, Any] = {
            "model_id": model_id,
            "outer_test_fold": fold,
            "eval_template": template,
        }
        for field in fields:
            left = float(protocol_rows["id_selected"][field])
            right = float(protocol_rows["mixed_selected"][field])
            result[f"id_{field}"] = left
            result[f"mixed_{field}"] = right
            result[f"mixed_minus_id_{field}"] = right - left
        output.append(result)
    return output


def _set_null(row: Dict[str, Any], field: str, reason: str) -> None:
    row[field] = None
    row[f"{field}_reason"] = reason


def _complete_template_values(
    index: Mapping[str, Any], templates: Sequence[str], field: str
) -> Tuple[Optional[List[float]], Optional[str]]:
    missing = [template for template in templates if template not in index]
    if missing:
        return None, f"missing {field} for test-only templates: {missing}"
    try:
        return [float(index[template]) for template in templates], None
    except (TypeError, ValueError):
        return None, f"non-numeric {field} in test-only template rows"


def _robust_solver_passes(
    audit: Mapping[str, Any],
    agreement_threshold: float = DEFAULT_AGREEMENT_THRESHOLD,
    accuracy_tolerance: float = DEFAULT_ACCURACY_TOLERANCE,
) -> bool:
    warnings = audit.get("robust_fit_warnings")
    templates = audit.get("templates")
    if not isinstance(warnings, list) or warnings:
        return False
    if not isinstance(templates, list) or not templates:
        return False
    for row in templates:
        agreement = row.get("prediction_agreement")
        delta = row.get("robust_minus_original_accuracy")
        if agreement is None or delta is None:
            return False
        if float(agreement) < agreement_threshold or abs(float(delta)) > accuracy_tolerance:
            return False
    return True


def _excluded_llama_l32_linearsvc(audit: Mapping[str, Any], source: str) -> bool:
    return (
        source == "factorial"
        and "llama" in str(audit.get("model_id", "")).lower()
        and str(audit.get("run_id", "")) == "nested_readout_last_prompt_token"
        and str(audit.get("selection_protocol", "")) == "mixed_selected"
        and int(audit.get("layer", -1)) == 32
        and str(audit.get("config", {}).get("classifier", "")).lower() == "linearsvc"
    )


def summarize_factorial_readouts(
    factorial_result: Mapping[str, Any],
    convergence_result: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Summarize mixed-vs-ID behavior across the nine frozen test-only templates."""
    templates = [str(item) for item in factorial_result.get("test_only_templates", [])]
    if len(templates) != 9 or len(set(templates)) != 9:
        raise ValueError(
            "Factorial JSON must declare exactly nine unique test_only_templates for this audit"
        )
    paired_groups: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for paired in factorial_result.get("readout_paired_comparisons", []):
        run_id = str(paired.get("run_id", ""))
        if not run_id.startswith(READOUT_PREFIX):
            continue
        key = (str(paired.get("model_id", "")), run_id)
        template = str(paired.get("eval_template", ""))
        value = paired.get("mixed_minus_id")
        if value is not None:
            paired_groups.setdefault(key, {})[template] = value

    aggregate_groups: Dict[Tuple[str, str, str], Dict[str, Mapping[str, Any]]] = {}
    for metric in factorial_result.get("aggregate_metrics", []):
        run_id = str(metric.get("run_id", ""))
        protocol = str(metric.get("selection_protocol", ""))
        if not run_id.startswith(READOUT_PREFIX) or protocol not in PAGE_PROTOCOLS:
            continue
        key = (str(metric.get("model_id", "")), run_id, protocol)
        aggregate_groups.setdefault(key, {})[str(metric.get("eval_template", ""))] = metric

    group_keys = sorted(
        set(paired_groups) | {(model_id, run_id) for model_id, run_id, _ in aggregate_groups}
    )
    if not group_keys:
        raise ValueError("Factorial JSON contains no readout-constrained results")
    convergence_audits = convergence_result.get("audits")
    convergence_available = isinstance(convergence_audits, list)
    audits = convergence_audits if convergence_available else []
    output: List[Dict[str, Any]] = []
    for model_id, run_id in group_keys:
        readout = run_id[len(READOUT_PREFIX) :]
        row: Dict[str, Any] = {
            "model_id": model_id,
            "readout": readout,
            "run_id": run_id,
            "comparison_protocol": "mixed_selected_minus_id_selected",
            "test_only_template_count": len(templates),
        }
        deltas, delta_reason = _complete_template_values(
            paired_groups.get((model_id, run_id), {}), templates, "mixed_minus_id"
        )
        if deltas is None:
            for field in (
                "mean_absolute_mixed_minus_id_delta",
                "mixed_minus_id_delta_sd",
                "worst_template_delta",
                "worst_template",
                "sign_reversal_rate",
            ):
                _set_null(row, field, str(delta_reason))
        else:
            row["mean_absolute_mixed_minus_id_delta"] = float(
                statistics.mean(abs(value) for value in deltas)
            )
            row["mean_absolute_mixed_minus_id_delta_reason"] = None
            row["mixed_minus_id_delta_sd"] = float(statistics.stdev(deltas))
            row["mixed_minus_id_delta_sd_reason"] = None
            worst_index = min(range(len(deltas)), key=lambda index: deltas[index])
            row["worst_template_delta"] = deltas[worst_index]
            row["worst_template_delta_reason"] = None
            row["worst_template"] = templates[worst_index]
            row["worst_template_reason"] = None
            positive = sum(value > 0.0 for value in deltas)
            negative = sum(value < 0.0 for value in deltas)
            nonzero = positive + negative
            row["sign_reversal_rate"] = float(min(positive, negative) / nonzero) if nonzero else 0.0
            row["sign_reversal_rate_reason"] = None

        id_metrics = aggregate_groups.get((model_id, run_id, "id_selected"), {})
        mixed_metrics = aggregate_groups.get((model_id, run_id, "mixed_selected"), {})
        missing_pred = [
            template
            for template in templates
            if template not in id_metrics
            or template not in mixed_metrics
            or id_metrics[template].get("positive_pred_rate") is None
            or mixed_metrics[template].get("positive_pred_rate") is None
        ]
        if missing_pred:
            _set_null(
                row,
                "max_prediction_marginal_drift",
                f"missing positive_pred_rate for test-only templates: {missing_pred}",
            )
            _set_null(
                row,
                "max_prediction_marginal_drift_template",
                f"missing positive_pred_rate for test-only templates: {missing_pred}",
            )
        else:
            pred_drift = [
                float(mixed_metrics[template]["positive_pred_rate"])
                - float(id_metrics[template]["positive_pred_rate"])
                for template in templates
            ]
            max_index = max(range(len(pred_drift)), key=lambda index: abs(pred_drift[index]))
            row["max_prediction_marginal_drift"] = abs(pred_drift[max_index])
            row["max_prediction_marginal_drift_reason"] = None
            row["max_prediction_marginal_drift_template"] = templates[max_index]
            row["max_prediction_marginal_drift_template_reason"] = None

        missing_auroc = [
            template
            for template in templates
            if template not in id_metrics
            or template not in mixed_metrics
            or id_metrics[template].get("auroc") is None
            or mixed_metrics[template].get("auroc") is None
        ]
        if missing_auroc:
            _set_null(
                row,
                "mean_auroc_drop",
                f"missing auroc for test-only templates: {missing_auroc}",
            )
        else:
            row["mean_auroc_drop"] = float(
                statistics.mean(
                    float(id_metrics[template]["auroc"]) - float(mixed_metrics[template]["auroc"])
                    for template in templates
                )
            )
            row["mean_auroc_drop_reason"] = None

        group_audits = [
            audit
            for audit in audits
            if str(audit.get("model_id")) == model_id and str(audit.get("run_id")) == run_id
        ]
        if not convergence_available or not group_audits:
            _set_null(
                row,
                "solver_gate_failure_count",
                "no matching factorial convergence audit rows",
            )
        else:
            row["solver_gate_failure_count"] = sum(
                not _robust_solver_passes(audit) for audit in group_audits
            )
            row["solver_gate_failure_count_reason"] = None
            row["solver_gate_failure_count_by_protocol"] = {
                protocol: sum(
                    str(audit.get("selection_protocol")) == protocol
                    and not _robust_solver_passes(audit)
                    for audit in group_audits
                )
                for protocol in PAGE_PROTOCOLS
            }
        excluded = any(
            _excluded_llama_l32_linearsvc(audit, "factorial") for audit in group_audits
        ) or ("llama" in model_id.lower() and readout == "last_prompt_token")
        row["claim_status"] = "excluded_from_confirmatory" if excluded else "descriptive_posthoc"
        row["claim_status_reason"] = (
            "Llama last-prompt L32 LinearSVC selection remains explicitly excluded"
            if excluded
            else "post-hoc descriptive readout summary"
        )
        output.append(row)
    return output


def convergence_config_id(audit: Mapping[str, Any], source: str) -> str:
    identity = {
        "source": source,
        "model_id": str(audit.get("model_id", "")),
        "run_id": str(audit.get("run_id", "")),
        "selection_protocol": str(audit.get("selection_protocol", "")),
        "outer_test_fold": int(audit.get("outer_test_fold", -1)),
        "representation": audit.get("representation"),
        "layer": int(audit.get("layer", -1)),
        "config": dict(audit.get("config", {})),
    }
    return json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def replay_gate_sensitivity(
    convergence_result: Mapping[str, Any], *, source: str
) -> List[Dict[str, Any]]:
    """Evaluate robust thresholds while reporting exact canonical replay separately."""
    audits = convergence_result.get("audits")
    if not isinstance(audits, list):
        raise ValueError(f"{source} convergence JSON has no audits list")
    canonical_matches = sorted(
        convergence_config_id(audit, source)
        for audit in audits
        if audit.get("canonical_reproduced") is True
    )
    canonical_mismatches = sorted(
        convergence_config_id(audit, source)
        for audit in audits
        if audit.get("canonical_reproduced") is not True
    )
    output: List[Dict[str, Any]] = []
    for agreement in AGREEMENT_THRESHOLDS:
        for tolerance in ACCURACY_TOLERANCES:
            robust_passed: List[str] = []
            robust_failed: List[str] = []
            excluded: List[str] = []
            eligible: List[str] = []
            for audit in audits:
                config_id = convergence_config_id(audit, source)
                is_excluded = _excluded_llama_l32_linearsvc(audit, source)
                if is_excluded:
                    excluded.append(config_id)
                if _robust_solver_passes(audit, agreement, tolerance):
                    robust_passed.append(config_id)
                    if audit.get("canonical_reproduced") is True and not is_excluded:
                        eligible.append(config_id)
                else:
                    robust_failed.append(config_id)
            output.append(
                {
                    "source": source,
                    "agreement_threshold": agreement,
                    "accuracy_tolerance": tolerance,
                    "audited_count": len(audits),
                    "robust_threshold_pass_count": len(robust_passed),
                    "robust_threshold_fail_count": len(robust_failed),
                    "robust_threshold_pass_config_ids": sorted(robust_passed),
                    "robust_threshold_fail_config_ids": sorted(robust_failed),
                    "exact_canonical_match_count": len(canonical_matches),
                    "exact_canonical_mismatch_count": len(canonical_mismatches),
                    "exact_canonical_match_config_ids": canonical_matches,
                    "exact_canonical_mismatch_config_ids": canonical_mismatches,
                    "explicitly_excluded_config_ids": sorted(excluded),
                    "confirmatory_eligible_count": len(eligible),
                    "confirmatory_eligible_config_ids": sorted(eligible),
                    "claim_boundary": (
                        "robust threshold sensitivity is descriptive; exact canonical "
                        "reproduction and exclusions are separate immutable gates"
                    ),
                }
            )
    return output


def build_posthoc_audit(
    *,
    page_result: Mapping[str, Any],
    factorial_result: Mapping[str, Any],
    page_convergence: Mapping[str, Any],
    factorial_convergence: Mapping[str, Any],
    inputs: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    selections = page_selection_audit(page_result)
    return {
        "protocol": AUDIT_PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "inputs": dict(inputs or {}),
        "claim_boundary": {
            "status": "conditional_and_descriptive",
            "page": "conditional on the realized canonical Phase 38 outer-fold assignment",
            "factorial": "post-hoc descriptive sensitivity across frozen test-only templates",
            "gate": "descriptive replay; threshold relaxation does not restore exclusions",
        },
        "page_nested": {
            "selection_by_outer_fold": selections,
            "selection_stability": selection_stability_summary(selections),
            "mixed_minus_id_by_outer_fold_template": page_fold_effect_audit(page_result),
        },
        "factorial_readouts": summarize_factorial_readouts(factorial_result, factorial_convergence),
        "replay_gate_sensitivity": {
            "agreement_thresholds": list(AGREEMENT_THRESHOLDS),
            "accuracy_tolerances": list(ACCURACY_TOLERANCES),
            "sensitivity_definition": (
                "warning-free robust refit AND every template meets agreement and absolute "
                "accuracy-change thresholds; exact canonical replay is reported separately"
            ),
            "confirmatory_eligibility_definition": (
                "robust threshold pass AND exact canonical reproduction AND not explicitly excluded"
            ),
            "page": replay_gate_sensitivity(page_convergence, source="page"),
            "factorial": replay_gate_sensitivity(factorial_convergence, source="factorial"),
            "immutable_exclusion": (
                "Llama last-prompt-token L32 LinearSVC remains excluded from confirmatory claims"
            ),
        },
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_markdown(result: Mapping[str, Any], path: Path) -> None:
    lines = [
        "# Phase 40 FEVER Reviewer Post-hoc Audit",
        "",
        "Claim boundary: **conditional/descriptive**. Page results condition on the realized",
        "canonical outer-fold assignment; factorial and replay-grid results are post-hoc",
        "sensitivity summaries and do not create confirmatory evidence.",
        "",
        "## Page selection stability",
        "",
        "| model | protocol | fold | selected | score | top-2 gap |",
        "| --- | --- | ---: | --- | ---: | ---: |",
    ]
    for row in result["page_nested"]["selection_by_outer_fold"]:
        lines.append(
            f"| {row['model_id']} | {row['selection_protocol']} | "
            f"{row['outer_test_fold']} | `{json.dumps(row['selected_config'], sort_keys=True)}` | "
            f"{_fmt(row['selection_score'])} | {_fmt(row['top2_gap'])} |"
        )
    lines.extend(
        [
            "",
            "| model | protocol | entropy (bits) | unique configs | min gap | median gap |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in result["page_nested"]["selection_stability"]:
        lines.append(
            f"| {row['model_id']} | {row['selection_protocol']} | "
            f"{_fmt(row['selection_entropy_bits'])} | {row['unique_config_count']} | "
            f"{_fmt(row['minimum_top2_gap'])} | {_fmt(row['median_top2_gap'])} |"
        )
    lines.extend(
        [
            "",
            "## Page mixed-minus-ID fold effects",
            "",
            "| model | fold | template | accuracy | BAcc | AUROC | pred+ |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in result["page_nested"]["mixed_minus_id_by_outer_fold_template"]:
        lines.append(
            f"| {row['model_id']} | {row['outer_test_fold']} | {row['eval_template']} | "
            f"{_fmt(row['mixed_minus_id_accuracy'])} | "
            f"{_fmt(row['mixed_minus_id_balanced_accuracy'])} | "
            f"{_fmt(row['mixed_minus_id_auroc'])} | "
            f"{_fmt(row['mixed_minus_id_positive_pred_rate'])} |"
        )
    lines.extend(
        [
            "",
            "## Factorial readout stability",
            "",
            (
                "| model | readout | mean |delta| | SD | worst template/delta | sign reversal | "
                "max pred drift | mean AUROC drop | solver failures | status |"
            ),
            "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in result["factorial_readouts"]:
        lines.append(
            f"| {row['model_id']} | {row['readout']} | "
            f"{_fmt(row['mean_absolute_mixed_minus_id_delta'])} | "
            f"{_fmt(row['mixed_minus_id_delta_sd'])} | "
            f"{_fmt(row['worst_template'])}/{_fmt(row['worst_template_delta'])} | "
            f"{_fmt(row['sign_reversal_rate'])} | "
            f"{_fmt(row['max_prediction_marginal_drift'])} | "
            f"{_fmt(row['mean_auroc_drop'])} | "
            f"{_fmt(row['solver_gate_failure_count'])} | {row['claim_status']} |"
        )
    lines.extend(
        [
            "",
            "Null cells are accompanied by metric-specific reasons in the JSON artifact.",
            "The Llama last-prompt-token L32 LinearSVC result remains explicitly excluded.",
            "",
            "## Replay gate sensitivity",
            "",
            "| source | agreement | accuracy tolerance | robust pass/audited | robust fail | "
            "canonical mismatch | eligible |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for source in ("page", "factorial"):
        for row in result["replay_gate_sensitivity"][source]:
            lines.append(
                f"| {source} | {_fmt(row['agreement_threshold'], 3)} | "
                f"{_fmt(row['accuracy_tolerance'], 3)} | "
                f"{row['robust_threshold_pass_count']}/{row['audited_count']} | "
                f"{row['robust_threshold_fail_count']} | "
                f"{row['exact_canonical_mismatch_count']} | "
                f"{row['confirmatory_eligible_count']} |"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page-nested", required=True)
    parser.add_argument("--factorial", required=True)
    parser.add_argument("--page-convergence", required=True)
    parser.add_argument("--factorial-convergence", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    input_paths = {
        "page_nested": args.page_nested,
        "factorial": args.factorial,
        "page_convergence": args.page_convergence,
        "factorial_convergence": args.factorial_convergence,
    }
    result = build_posthoc_audit(
        page_result=read_json(Path(args.page_nested)),
        factorial_result=read_json(Path(args.factorial)),
        page_convergence=read_json(Path(args.page_convergence)),
        factorial_convergence=read_json(Path(args.factorial_convergence)),
        inputs=input_paths,
    )
    write_json(result, Path(args.output_json))
    write_markdown(result, Path(args.report_md))
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
