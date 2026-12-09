"""Paired statistics over per-example probe prediction exports."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def parse_split_pair(raw: str) -> Tuple[str, str]:
    if ":" in raw:
        left, right = raw.split(":", 1)
    elif "," in raw:
        left, right = raw.split(",", 1)
    else:
        raise ValueError(f"Split pair must be LEFT:RIGHT or LEFT,RIGHT: {raw}")
    left = left.strip()
    right = right.strip()
    if not left or not right:
        raise ValueError(f"Invalid split pair: {raw}")
    return left, right


def semantic_key(record: Mapping[str, Any]) -> str:
    for field in ("semantic_id", "example_id", "row_index"):
        value = record.get(field)
        if value is not None and str(value) != "":
            return str(value)
    raise ValueError(f"Prediction record is missing semantic/example/row id: {record}")


def source_key(record: Mapping[str, Any]) -> str:
    return str(record.get("activations") or record.get("metadata") or "predictions")


def aggregate_by_semantic_id(
    records: Iterable[Mapping[str, Any]],
    *,
    task: str,
) -> Dict[Tuple[str, int, str], Dict[str, Dict[str, Any]]]:
    grouped: DefaultDict[Tuple[str, int, str, str], List[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        if str(record.get("kind", "linear_probe")) != "linear_probe":
            continue
        if str(record.get("task", "")) != task:
            continue
        key = (
            source_key(record),
            int(record.get("layer", -1)),
            str(record.get("split", "")),
            semantic_key(record),
        )
        grouped[key].append(record)

    aggregated: Dict[Tuple[str, int, str], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for (source, layer, split, semantic_id), items in grouped.items():
        correct = np.array([bool(item.get("correct")) for item in items], dtype=np.float64)
        aggregated[(source, layer, split)][semantic_id] = {
            "semantic_id": semantic_id,
            "n_predictions": int(len(items)),
            "accuracy": float(correct.mean()) if len(correct) else 0.0,
            "all_correct": bool(correct.all()) if len(correct) else False,
        }
    return dict(aggregated)


def bootstrap_delta_ci(
    left: np.ndarray,
    right: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> Optional[Tuple[float, float]]:
    if samples <= 0 or len(left) == 0:
        return None
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(left), size=(samples, len(left)))
    deltas = left[indices].mean(axis=1) - right[indices].mean(axis=1)
    low, high = np.quantile(deltas, [0.025, 0.975])
    return float(low), float(high)


def mcnemar_chi2_and_p(left_correct: np.ndarray, right_correct: np.ndarray) -> Tuple[float, float]:
    left_only = int(np.sum(np.logical_and(left_correct, np.logical_not(right_correct))))
    right_only = int(np.sum(np.logical_and(np.logical_not(left_correct), right_correct)))
    disagreements = left_only + right_only
    if disagreements == 0:
        return 0.0, 1.0
    chi2 = (abs(left_only - right_only) - 1.0) ** 2 / float(disagreements)
    return float(chi2), float(math.erfc(math.sqrt(max(0.0, chi2) / 2.0)))


def build_paired_stats(
    records: Sequence[Mapping[str, Any]],
    *,
    split_pairs: Sequence[Tuple[str, str]],
    task: str = "target_label",
    bootstrap_samples: int = 10_000,
    seed: int = 19,
) -> Dict[str, Any]:
    grouped = aggregate_by_semantic_id(records, task=task)
    sources = sorted({key[0] for key in grouped})
    layers = sorted({key[1] for key in grouped})
    rows: List[Dict[str, Any]] = []
    row_seed = seed
    for source in sources:
        for layer in layers:
            for left_split, right_split in split_pairs:
                left_group = grouped.get((source, layer, left_split), {})
                right_group = grouped.get((source, layer, right_split), {})
                paired_ids = sorted(set(left_group).intersection(right_group))
                if not paired_ids:
                    continue
                left_acc = np.array([left_group[item]["accuracy"] for item in paired_ids])
                right_acc = np.array([right_group[item]["accuracy"] for item in paired_ids])
                left_tie = left_acc == 0.5
                right_tie = right_acc == 0.5
                left_correct = left_acc > 0.5
                right_correct = right_acc > 0.5
                both_correct = int(np.sum(np.logical_and(left_correct, right_correct)))
                left_only = int(np.sum(np.logical_and(left_correct, np.logical_not(right_correct))))
                right_only = int(np.sum(np.logical_and(np.logical_not(left_correct), right_correct)))
                both_wrong = int(
                    np.sum(np.logical_and(np.logical_not(left_correct), np.logical_not(right_correct)))
                )
                chi2, p_value = mcnemar_chi2_and_p(left_correct, right_correct)
                delta_ci = bootstrap_delta_ci(
                    left_acc,
                    right_acc,
                    samples=bootstrap_samples,
                    seed=row_seed,
                )
                row_seed += 1
                rows.append(
                    {
                        "source": source,
                        "task": task,
                        "layer": int(layer),
                        "left_split": left_split,
                        "right_split": right_split,
                        "paired_semantic_ids": int(len(paired_ids)),
                        "left_accuracy": float(left_acc.mean()),
                        "right_accuracy": float(right_acc.mean()),
                        "left_minus_right": float(left_acc.mean() - right_acc.mean()),
                        "left_minus_right_bootstrap_95": list(delta_ci) if delta_ci else None,
                        "left_ties": int(np.sum(left_tie)),
                        "right_ties": int(np.sum(right_tie)),
                        "both_correct": both_correct,
                        "left_only_correct": left_only,
                        "right_only_correct": right_only,
                        "both_wrong": both_wrong,
                        "mcnemar_chi2_continuity": chi2,
                        "mcnemar_chi2_p_approx": p_value,
                    }
                )
    return {
        "task": task,
        "split_pairs": [
            {"left": left, "right": right} for left, right in split_pairs
        ],
        "bootstrap_samples": int(bootstrap_samples),
        "rows": rows,
    }


def fmt_number(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if value > 0.0 and value < 0.001:
        return "<0.001"
    return f"{float(value):.{digits}f}"


def fmt_ci(value: Optional[Sequence[float]]) -> str:
    if not value:
        return "n/a"
    return f"[{float(value[0]):.3f}, {float(value[1]):.3f}]"


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Paired Prediction Statistics",
        "",
        "Rows are paired by `semantic_id` after aggregating all prediction records for the same split, layer, and semantic item.",
        "",
        "| layer | left split | right split | paired ids | left acc | right acc | delta | delta 95% | left ties | right ties | left only | right only | McNemar p |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["rows"]:
        lines.append(
            "| {layer} | {left} | {right} | {n} | {left_acc} | {right_acc} | "
            "{delta} | {ci} | {left_ties} | {right_ties} | {left_only} | "
            "{right_only} | {p} |".format(
                layer=row["layer"],
                left=row["left_split"],
                right=row["right_split"],
                n=row["paired_semantic_ids"],
                left_acc=fmt_number(row["left_accuracy"]),
                right_acc=fmt_number(row["right_accuracy"]),
                delta=fmt_number(row["left_minus_right"]),
                ci=fmt_ci(row.get("left_minus_right_bootstrap_95")),
                left_ties=row.get("left_ties", 0),
                right_ties=row.get("right_ties", 0),
                left_only=row["left_only_correct"],
                right_only=row["right_only_correct"],
                p=fmt_number(row.get("mcnemar_chi2_p_approx")),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", action="append", required=True, help="Prediction JSONL file.")
    parser.add_argument(
        "--split-pair",
        action="append",
        default=[],
        help="Paired split comparison as LEFT:RIGHT. May be repeated.",
    )
    parser.add_argument("--task", default="target_label")
    parser.add_argument("--output", required=True)
    parser.add_argument("--report-md")
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    records: List[Dict[str, Any]] = []
    for raw_path in args.predictions:
        records.extend(read_jsonl(Path(raw_path)))
    split_pairs = (
        [parse_split_pair(raw) for raw in args.split_pair]
        if args.split_pair
        else [
            ("confounded_id", "counterfactual"),
            ("grouped_random", "counterfactual"),
            ("random", "counterfactual"),
        ]
    )
    result = build_paired_stats(
        records,
        split_pairs=split_pairs,
        task=args.task,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    write_json(result, Path(args.output))
    if args.report_md:
        write_markdown_report(result, Path(args.report_md))
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
