"""Rank confounds from existing Probe Hygiene result JSON files."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple


DEFAULT_WEIGHTS = {
    "hidden_decodability": 0.30,
    "target_association": 0.50,
    "split_instability": 0.20,
}


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def parse_labeled_path(raw: str) -> Tuple[str, Path]:
    if "=" not in raw:
        path = Path(raw)
        return path.stem, path
    label, path = raw.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"Missing label in input: {raw}")
    return label, Path(path)


def class_count(row: Mapping[str, Any]) -> int:
    labels = set()
    for key in ("train_classes", "test_classes"):
        values = row.get(key, [])
        if isinstance(values, list):
            labels.update(str(value) for value in values)
    return max(1, len(labels))


def normalized_balanced_decodability(row: Mapping[str, Any]) -> float:
    classes = class_count(row)
    if classes <= 1:
        return 0.0
    chance = 1.0 / float(classes)
    balanced = float(row.get("balanced_accuracy", row.get("accuracy", 0.0)))
    return clamp01((balanced - chance) / max(1e-12, 1.0 - chance))


def normalized_target_association(row: Mapping[str, Any], target_chance: float) -> float:
    balanced = float(row.get("balanced_accuracy", row.get("accuracy", 0.0)))
    return clamp01(abs(balanced - target_chance) / max(1e-12, 1.0 - target_chance))


def metadata_by_split(rows: Sequence[Mapping[str, Any]], feature: str) -> Dict[str, Dict[str, float]]:
    by_split: Dict[str, Dict[str, float]] = {}
    for row in rows:
        if str(row.get("feature", "")) != feature:
            continue
        split = str(row.get("split", ""))
        by_split[split] = {
            "accuracy": float(row.get("accuracy", 0.0)),
            "balanced_accuracy": float(row.get("balanced_accuracy", row.get("accuracy", 0.0))),
            "macro_f1": float(row.get("macro_f1", 0.0)),
            "majority_accuracy": float(row.get("majority_accuracy", 0.0)),
        }
    return by_split


def split_instability_score(rows: Sequence[Mapping[str, Any]], feature: str) -> float:
    by_split = metadata_by_split(rows, feature)
    if "confounded_id" in by_split and "counterfactual" in by_split:
        return clamp01(
            abs(
                by_split["confounded_id"]["balanced_accuracy"]
                - by_split["counterfactual"]["balanced_accuracy"]
            )
        )
    values = [row["balanced_accuracy"] for row in by_split.values()]
    if len(values) < 2:
        return 0.0
    return clamp01(max(values) - min(values))


def compact_probe_row(row: Mapping[str, Any], score: float) -> Dict[str, Any]:
    compact = {
        "score": float(score),
        "split": row.get("split"),
        "accuracy": float(row.get("accuracy", 0.0)),
        "balanced_accuracy": float(row.get("balanced_accuracy", row.get("accuracy", 0.0))),
        "majority_accuracy": float(row.get("majority_accuracy", 0.0)),
    }
    if "layer" in row:
        compact["layer"] = int(row["layer"])
    if "task" in row:
        compact["task"] = row["task"]
    if "feature" in row:
        compact["feature"] = row["feature"]
    return compact


def erasure_evidence(
    residualized_rows: Sequence[Mapping[str, Any]],
    feature: str,
) -> List[Dict[str, Any]]:
    rows = []
    for row in residualized_rows:
        if str(row.get("residualized_feature", "")) != feature:
            continue
        rows.append(
            {
                "method": row.get("erasure_method"),
                "split": row.get("split"),
                "layer": int(row.get("layer", -1)),
                "target_accuracy": float(row.get("accuracy", 0.0)),
                "target_balanced_accuracy": float(
                    row.get("balanced_accuracy", row.get("accuracy", 0.0))
                ),
                "template_leak_accuracy": float(row.get("confound_leakage_accuracy", 0.0)),
                "template_leak_balanced_accuracy": float(
                    row.get(
                        "confound_leakage_balanced_accuracy",
                        row.get("confound_leakage_accuracy", 0.0),
                    )
                ),
                "removed_rank": int(row.get("removed_rank", 0)),
            }
        )
    return sorted(rows, key=lambda item: (str(item["split"]), str(item["method"])))


def all_confound_names(result: Mapping[str, Any], target: str) -> List[str]:
    names = set()
    for row in result.get("linear_probes", []):
        task = str(row.get("task", ""))
        if task and task != target:
            names.add(task)
    for row in result.get("metadata_baselines", []):
        feature = str(row.get("feature", ""))
        if feature:
            names.add(feature)
    for row in result.get("residualized_probes", []):
        feature = str(row.get("residualized_feature", ""))
        if feature:
            names.add(feature)
    return sorted(names)


def summarize_confound(
    result: Mapping[str, Any],
    feature: str,
    target: str,
    target_chance: float,
    weights: Mapping[str, float],
) -> Dict[str, Any]:
    linear_rows = [
        row for row in result.get("linear_probes", []) if str(row.get("task", "")) == feature
    ]
    metadata_rows = [
        row
        for row in result.get("metadata_baselines", [])
        if str(row.get("feature", "")) == feature and str(row.get("target", target)) == target
    ]
    hidden_scored = [
        (normalized_balanced_decodability(row), row) for row in linear_rows
    ]
    metadata_scored = [
        (normalized_target_association(row, target_chance), row) for row in metadata_rows
    ]
    hidden_score, hidden_row = max(hidden_scored, default=(0.0, {}), key=lambda item: item[0])
    association_score, association_row = max(
        metadata_scored, default=(0.0, {}), key=lambda item: item[0]
    )
    instability = split_instability_score(metadata_rows, feature)
    risk = (
        weights["hidden_decodability"] * hidden_score
        + weights["target_association"] * association_score
        + weights["split_instability"] * instability
    )
    return {
        "confound": feature,
        "risk_score": float(risk),
        "hidden_decodability_score": float(hidden_score),
        "target_association_score": float(association_score),
        "split_instability_score": float(instability),
        "best_hidden_probe": compact_probe_row(hidden_row, hidden_score) if hidden_row else None,
        "best_metadata_baseline": (
            compact_probe_row(association_row, association_score) if association_row else None
        ),
        "metadata_by_split": metadata_by_split(metadata_rows, feature),
        "erasure_evidence": erasure_evidence(result.get("residualized_probes", []), feature),
    }


def merge_results(primary: Mapping[str, Any], extra: Mapping[str, Any]) -> Dict[str, Any]:
    merged = dict(primary)
    for key in ("linear_probes", "metadata_baselines", "residualized_probes", "label_shuffle_controls"):
        merged[key] = list(primary.get(key, [])) + list(extra.get(key, []))
    return merged


def rank_single_result(
    label: str,
    result: Mapping[str, Any],
    target: str,
    target_chance: float,
    weights: Mapping[str, float],
) -> Dict[str, Any]:
    rows = [
        summarize_confound(result, feature, target, target_chance, weights)
        for feature in all_confound_names(result, target)
    ]
    rows.sort(key=lambda item: item["risk_score"], reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return {
        "label": label,
        "num_rows": result.get("num_rows"),
        "layers": result.get("layers"),
        "ranked_confounds": rows,
    }


def aggregate_rankings(model_summaries: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: MutableMapping[str, List[Tuple[str, Mapping[str, Any]]]] = defaultdict(list)
    for summary in model_summaries:
        label = str(summary["label"])
        for row in summary["ranked_confounds"]:
            grouped[str(row["confound"])].append((label, row))

    aggregate = []
    for confound, items in grouped.items():
        risks = [float(row["risk_score"]) for _, row in items]
        hidden = [float(row["hidden_decodability_score"]) for _, row in items]
        assoc = [float(row["target_association_score"]) for _, row in items]
        instability = [float(row["split_instability_score"]) for _, row in items]
        aggregate.append(
            {
                "confound": confound,
                "mean_risk_score": float(sum(risks) / len(risks)),
                "max_risk_score": float(max(risks)),
                "mean_hidden_decodability_score": float(sum(hidden) / len(hidden)),
                "mean_target_association_score": float(sum(assoc) / len(assoc)),
                "mean_split_instability_score": float(sum(instability) / len(instability)),
                "num_models": len(items),
                "model_scores": {
                    label: float(row["risk_score"]) for label, row in sorted(items)
                },
            }
        )
    aggregate.sort(key=lambda item: item["mean_risk_score"], reverse=True)
    for rank, row in enumerate(aggregate, start=1):
        row["rank"] = rank
    return aggregate


def format_optional_probe(row: Optional[Mapping[str, Any]]) -> str:
    if not row:
        return ""
    pieces = []
    if row.get("split") is not None:
        pieces.append(str(row["split"]))
    if row.get("layer") is not None:
        pieces.append(f"L{row['layer']}")
    pieces.append(f"bal={float(row['balanced_accuracy']):.3f}")
    return " ".join(pieces)


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Confound Ranking Report",
        "",
        f"- Target: `{result['target']}`",
        f"- Target chance baseline: {float(result['target_chance']):.3f}",
        "- Risk score: `0.30 * hidden_decodability + 0.50 * target_association + "
        "0.20 * split_instability`.",
        "- Hidden decodability is normalized `H -> confound` balanced accuracy above chance.",
        "- Target association is absolute metadata-only `confound -> target` deviation from chance.",
        "- Split instability is the metadata association change between `confounded_id` and `counterfactual` when both are available.",
        "",
        "## Aggregate Ranking",
        "",
        "| rank | confound | mean risk | max risk | hidden | target assoc | split instability | models |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["aggregate_ranking"]:
        lines.append(
            "| {rank} | {confound} | {mean_risk_score:.3f} | {max_risk_score:.3f} | "
            "{mean_hidden_decodability_score:.3f} | {mean_target_association_score:.3f} | "
            "{mean_split_instability_score:.3f} | {num_models} |".format(**row)
        )

    for summary in result["models"]:
        lines.extend(
            [
                "",
                f"## {summary['label']}",
                "",
                "| rank | confound | risk | hidden | target assoc | split instability | best hidden probe | best metadata baseline |",
                "| ---: | --- | ---: | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for row in summary["ranked_confounds"]:
            lines.append(
                "| {rank} | {confound} | {risk_score:.3f} | {hidden_decodability_score:.3f} | "
                "{target_association_score:.3f} | {split_instability_score:.3f} | {hidden} | {metadata} |".format(
                    rank=row["rank"],
                    confound=row["confound"],
                    risk_score=row["risk_score"],
                    hidden_decodability_score=row["hidden_decodability_score"],
                    target_association_score=row["target_association_score"],
                    split_instability_score=row["split_instability_score"],
                    hidden=format_optional_probe(row["best_hidden_probe"]),
                    metadata=format_optional_probe(row["best_metadata_baseline"]),
                )
            )
        erasure_rows = []
        for row in summary["ranked_confounds"]:
            for evidence in row["erasure_evidence"]:
                erasure_rows.append((row["confound"], evidence))
        if erasure_rows:
            lines.extend(
                [
                    "",
                    "### Erasure Evidence",
                    "",
                    "| confound | method | split | layer | target acc | target bal_acc | leak acc | leak bal_acc | removed rank |",
                    "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for confound, evidence in erasure_rows:
                lines.append(
                    "| {confound} | {method} | {split} | {layer} | {target_accuracy:.3f} | "
                    "{target_balanced_accuracy:.3f} | {template_leak_accuracy:.3f} | "
                    "{template_leak_balanced_accuracy:.3f} | {removed_rank} |".format(
                        confound=confound,
                        **evidence,
                    )
                )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def rank_confounds(
    result_paths: Sequence[Tuple[str, Path]],
    erasure_result_paths: Sequence[Tuple[str, Path]],
    output_json: Path,
    report_markdown: Optional[Path] = None,
    target: str = "target_label",
    target_chance: float = 0.5,
    weights: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    weights = dict(weights or DEFAULT_WEIGHTS)
    by_label: Dict[str, Dict[str, Any]] = {}
    for label, path in result_paths:
        by_label[label] = read_json(path)
    for label, path in erasure_result_paths:
        extra = read_json(path)
        by_label[label] = merge_results(by_label.get(label, {}), extra)
    if not by_label:
        raise ValueError("At least one result JSON is required")

    model_summaries = [
        rank_single_result(label, result, target, target_chance, weights)
        for label, result in sorted(by_label.items())
    ]
    output = {
        "target": target,
        "target_chance": target_chance,
        "weights": weights,
        "models": model_summaries,
        "aggregate_ranking": aggregate_rankings(model_summaries),
    }
    write_json(output, output_json)
    if report_markdown is not None:
        write_markdown_report(output, report_markdown)
    return output


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", action="append", required=True, help="LABEL=path/to/result.json")
    parser.add_argument(
        "--erasure-result",
        action="append",
        default=[],
        help="Optional LABEL=path/to/erasure_result.json merged into the same label",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--report-md")
    parser.add_argument("--target", default="target_label")
    parser.add_argument("--target-chance", type=float, default=0.5)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = rank_confounds(
        result_paths=[parse_labeled_path(item) for item in args.result],
        erasure_result_paths=[parse_labeled_path(item) for item in args.erasure_result],
        output_json=Path(args.output),
        report_markdown=Path(args.report_md) if args.report_md else None,
        target=args.target,
        target_chance=args.target_chance,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
