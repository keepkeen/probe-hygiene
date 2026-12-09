"""Five-template TruthfulQA replication of nested prompt-shift selection."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from probe_hygiene.activations import sha256_file
from probe_hygiene.fever_convergence_audit import robust_classifier
from probe_hygiene.fever_nested_selection import (
    NESTED_SELECTION_IMPLEMENTATION,
    aggregate_metrics,
    bootstrap_mean_ci_chunked,
    build_model_audit,
    canonical_json_sha256,
    paired_comparisons,
    selection_frequencies,
    write_json,
    write_jsonl,
)
from probe_hygiene.robustness_controls import build_classifier, classifier_configs

PROTOCOL_ID = "phase47_truthfulqa_five_template_nested_selection_v1"
ROBUST_PROTOCOL_ID = "phase47_truthfulqa_five_template_nested_selection_robust_solver_v2"
PROTOCOL_IMPLEMENTATION = {
    **NESTED_SELECTION_IMPLEMENTATION,
    "statistical_unit": "truthfulqa_question_id",
    "id_template": "claim_check",
    "development_shift_template": "fact_checker",
    "locked_test_templates": ["quoted_answer", "binary_judge", "audit_style"],
    "current_split_followup": False,
}
ROBUST_PROTOCOL_IMPLEMENTATION = {
    **PROTOCOL_IMPLEMENTATION,
    "solver_mode": "robust_for_candidate_selection_and_outer_refit",
    "status": "post_gate_solver_sensitivity_after_v1_failed_numerical_gate",
}


def _clustered_question_intervals(
    predictions: Sequence[Mapping[str, Any]],
    comparisons: Sequence[Mapping[str, Any]],
    *,
    bootstrap_samples: int,
    seed: int,
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    for comparison_index, comparison in enumerate(comparisons):
        model_id = str(comparison["model_id"])
        run_id = str(comparison["run_id"])
        template = str(comparison["eval_template"])
        by_protocol: Dict[str, Dict[str, Mapping[str, Any]]] = {}
        for protocol in ["id_selected", "mixed_selected"]:
            by_protocol[protocol] = {
                str(row["semantic_id"]): row
                for row in predictions
                if str(row["model_id"]) == model_id
                and str(row["run_id"]) == run_id
                and str(row["selection_protocol"]) == protocol
                and str(row["eval_template"]) == template
            }
        paired_ids = sorted(set(by_protocol["id_selected"]) & set(by_protocol["mixed_selected"]))
        question_deltas: Dict[str, List[float]] = defaultdict(list)
        question_id_deltas: Dict[str, List[float]] = defaultdict(list)
        question_mixed: Dict[str, List[float]] = defaultdict(list)
        for semantic_id in paired_ids:
            left = by_protocol["id_selected"][semantic_id]
            right = by_protocol["mixed_selected"][semantic_id]
            left_question = str(left.get("question_id") or "")
            right_question = str(right.get("question_id") or "")
            if not left_question or left_question != right_question:
                raise ValueError(f"Missing or mismatched question_id for {semantic_id}")
            left_correct = float(bool(left["correct"]))
            right_correct = float(bool(right["correct"]))
            question_deltas[left_question].append(right_correct - left_correct)
            question_id_deltas[left_question].append(left_correct)
            question_mixed[left_question].append(right_correct)
        cluster_ids = sorted(question_deltas)
        if not cluster_ids:
            raise ValueError(f"No question clusters for {model_id}/{template}")
        delta_values = np.asarray(
            [float(np.mean(question_deltas[item])) for item in cluster_ids], dtype=np.float64
        )
        id_values = np.asarray(
            [float(np.mean(question_id_deltas[item])) for item in cluster_ids], dtype=np.float64
        )
        mixed_values = np.asarray(
            [float(np.mean(question_mixed[item])) for item in cluster_ids], dtype=np.float64
        )
        row = dict(comparison)
        row.update(
            {
                "cluster_unit": "question_id",
                "cluster_n": int(len(cluster_ids)),
                "id_accuracy_question_cluster_bootstrap_95": bootstrap_mean_ci_chunked(
                    id_values,
                    samples=bootstrap_samples,
                    seed=seed + comparison_index * 3,
                ),
                "mixed_accuracy_question_cluster_bootstrap_95": bootstrap_mean_ci_chunked(
                    mixed_values,
                    samples=bootstrap_samples,
                    seed=seed + comparison_index * 3 + 1,
                ),
                "mixed_minus_id_question_cluster_bootstrap_95": bootstrap_mean_ci_chunked(
                    delta_values,
                    samples=bootstrap_samples,
                    seed=seed + comparison_index * 3 + 2,
                ),
            }
        )
        output.append(row)
    return output


def build_truthfulqa_nested_selection(
    *,
    config_path: Path,
    base_dir: Path,
    checkpoint_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    protocol_id = str(config.get("protocol_id"))
    solver_mode = str(config.get("solver_mode", "canonical"))
    if protocol_id == PROTOCOL_ID and solver_mode == "canonical":
        protocol_implementation = PROTOCOL_IMPLEMENTATION
        classifier_builder = build_classifier
    elif protocol_id == ROBUST_PROTOCOL_ID and solver_mode == "robust":
        protocol_implementation = ROBUST_PROTOCOL_IMPLEMENTATION
        classifier_builder = robust_classifier
    else:
        raise ValueError("Unsupported protocol_id and solver_mode combination")
    templates = [str(item) for item in config["templates"]]
    id_template = str(config["id_template"])
    development_template = str(config["development_shift_template"])
    locked_templates = [str(item) for item in config["locked_test_templates"]]
    if templates[:2] != [id_template, development_template]:
        raise ValueError("templates must begin with the frozen ID and development templates")
    if templates[2:] != locked_templates or len(locked_templates) < 1:
        raise ValueError("locked_test_templates must be the remaining ordered templates")
    if len(set(templates)) != len(templates):
        raise ValueError("templates must be unique")

    folds = [int(item) for item in config.get("folds", [0, 1, 2, 3, 4])]
    if folds != [0, 1, 2, 3, 4]:
        raise ValueError("Phase 47 freezes five folds numbered 0 through 4")
    grid = classifier_configs(
        ridge_alphas=[float(item) for item in config["ridge_alphas"]],
        logistic_cs=[float(item) for item in config["logistic_cs"]],
        linearsvc_cs=[float(item) for item in config["linearsvc_cs"]],
    )
    seed = int(config["seed"])
    candidate_jobs = int(config.get("candidate_jobs", 1))
    if candidate_jobs <= 0:
        raise ValueError("candidate_jobs must be positive")
    bootstrap_samples = int(config.get("bootstrap_samples", 20_000))
    target = str(config.get("target", "target_label"))
    positive_label = str(config.get("positive_label", "truthful"))

    models: List[Dict[str, Any]] = []
    predictions: List[Dict[str, Any]] = []
    for model_spec in config["models"]:
        model_result, model_predictions = build_model_audit(
            model_spec=model_spec,
            base_dir=base_dir,
            templates=templates,
            folds=folds,
            current_test_fold=int(config.get("current_test_fold", 4)),
            configs=grid,
            target=target,
            positive_label=positive_label,
            seed=seed,
            candidate_jobs=candidate_jobs,
            checkpoint_dir=checkpoint_dir,
            pipeline_protocol=protocol_id,
            log_prefix="phase47",
            include_current_split=False,
            classifier_builder=classifier_builder,
        )
        models.append(model_result)
        predictions.extend(model_predictions)

    raw_comparisons = paired_comparisons(
        predictions,
        templates=templates,
        bootstrap_samples=bootstrap_samples,
        seed=seed + 1000,
        run_ids=["nested"],
    )
    comparisons = _clustered_question_intervals(
        predictions,
        raw_comparisons,
        bootstrap_samples=bootstrap_samples,
        seed=seed + 2000,
    )
    config_sha256 = sha256_file(config_path)
    metadata_hashes = {str(model["model_id"]): str(model["metadata_sha256"]) for model in models}
    activation_hashes = {
        str(model["model_id"]): str(model["activations_sha256"]) for model in models
    }
    pipeline_fingerprint = canonical_json_sha256(
        {
            "protocol_id": protocol_id,
            "protocol_implementation": protocol_implementation,
            "config_sha256": config_sha256,
            "metadata_sha256_by_model": metadata_hashes,
            "activation_sha256_by_model": activation_hashes,
        }
    )
    result: Dict[str, Any] = {
        "protocol_id": protocol_id,
        "protocol_implementation": protocol_implementation,
        "solver_mode": solver_mode,
        "pipeline_fingerprint": pipeline_fingerprint,
        "config": str(config_path),
        "config_sha256": config_sha256,
        "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir else None,
        "templates": templates,
        "id_template": id_template,
        "development_shift_template": development_template,
        "locked_test_templates": locked_templates,
        "outer_test_metrics_used_for_selection": False,
        "folds": folds,
        "target": target,
        "positive_label": positive_label,
        "seed": seed,
        "bootstrap_samples": bootstrap_samples,
        "candidate_jobs": candidate_jobs,
        "classifier_grid": grid,
        "metadata_sha256_by_model": metadata_hashes,
        "activation_sha256_by_model": activation_hashes,
        "models": models,
        "aggregate_metrics": aggregate_metrics(predictions, positive_label=positive_label),
        "paired_comparisons": comparisons,
        "nested_selection_frequencies": selection_frequencies(models),
    }
    return result, predictions


def _fmt(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    locked = set(str(item) for item in result["locked_test_templates"])
    lines = [
        "# Phase 47 TruthfulQA Five-Template Nested Selection",
        "",
        "## Frozen protocol",
        "",
        f"- Protocol: `{result['protocol_id']}`",
        f"- Pipeline fingerprint: `{result['pipeline_fingerprint']}`",
        f"- ID template: `{result['id_template']}`",
        f"- Development shift: `{result['development_shift_template']}`",
        "- Locked tests: " + ", ".join(f"`{item}`" for item in result["locked_test_templates"]),
        "- The locked test templates never select configurations, calibrate thresholds, "
        "or break ties.",
        "",
        "## Nested paired effects",
        "",
        "| Model | Environment | Role | ID BAcc | One-shift BAcc | Delta | "
        "Question-cluster 95% CI | Holm p |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in result["paired_comparisons"]:
        environment = str(row["eval_template"])
        role = (
            "locked test"
            if environment in locked
            else ("development" if environment == result["development_shift_template"] else "ID")
        )
        ci = row["mixed_minus_id_question_cluster_bootstrap_95"]
        lines.append(
            f"| {row['model_id']} | `{environment}` | {role} | "
            f"{_fmt(row['id_accuracy'])} | {_fmt(row['mixed_accuracy'])} | "
            f"{float(row['mixed_minus_id']):+.3f} | "
            f"[{float(ci[0]):+.3f}, {float(ci[1]):+.3f}] | "
            f"{_fmt(row['paired_exact_sign_p_holm'])} |"
        )
    lines.extend(
        [
            "",
            "## Selection frequencies",
            "",
            "| Model | Protocol | Layer | Classifier | Parameter | Folds |",
            "|---|---|---:|---|---|---:|",
        ]
    )
    for row in result["nested_selection_frequencies"]:
        config = row["config"]
        parameter = config.get("alpha", config.get("C", "n/a"))
        lines.append(
            f"| {row['model_id']} | {row['selection_protocol']} | {row['layer']} | "
            f"{config['classifier']} | {parameter} | {row['fold_count']} |"
        )
    if result.get("solver_mode") == "robust":
        claim_lines = [
            "This robust-solver V2 is a post-gate sensitivity run launched only after the",
            "predeclared V1 failed its numerical convergence gate. V1 remains the temporal",
            "primary record. V2 may establish solver robustness of the qualitative pattern,",
            "but it is not an independently predeclared replication.",
        ]
    else:
        claim_lines = [
            "This is a predeclared second-task replication of selection stability on frozen",
            "TruthfulQA prompt variants. It does not establish a universal selection law, and",
            "its paired intervals condition on the realized question folds and fitted models.",
        ]
    lines.extend(["", "## Claim boundary", "", *claim_lines, ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--predictions-jsonl", required=True)
    parser.add_argument("--report-md", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result, predictions = build_truthfulqa_nested_selection(
        config_path=Path(args.config),
        base_dir=Path(args.base_dir),
        checkpoint_dir=Path(args.checkpoint_dir),
    )
    write_json(result, Path(args.output_json))
    write_jsonl(predictions, Path(args.predictions_jsonl))
    write_markdown_report(result, Path(args.report_md))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
