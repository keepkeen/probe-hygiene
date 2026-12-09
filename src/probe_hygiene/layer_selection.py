"""Compare in-distribution layer selection with counterfactual-robust layer selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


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


def metric_by_split_layer(result: Mapping[str, Any], task: str) -> Dict[Tuple[str, int], Mapping[str, Any]]:
    metrics: Dict[Tuple[str, int], Mapping[str, Any]] = {}
    for row in result.get("linear_probes", []):
        if str(row.get("task", "")) != task:
            continue
        metrics[(str(row.get("split", "")), int(row.get("layer", -1)))] = row
    return metrics


def choose_best_layer(
    metrics: Mapping[Tuple[str, int], Mapping[str, Any]],
    *,
    split: str,
) -> Optional[Mapping[str, Any]]:
    rows = [row for (row_split, _layer), row in metrics.items() if row_split == split]
    if not rows:
        return None
    return max(rows, key=lambda row: (float(row.get("accuracy", 0.0)), int(row.get("layer", -1))))


def accuracy_at(
    metrics: Mapping[Tuple[str, int], Mapping[str, Any]],
    *,
    split: str,
    layer: int,
) -> Optional[float]:
    row = metrics.get((split, layer))
    if row is None:
        return None
    return float(row.get("accuracy", row.get("balanced_accuracy", 0.0)))


def summarize_layer_selection(
    label: str,
    result: Mapping[str, Any],
    *,
    task: str,
    id_split: str,
    robust_split: str,
) -> Dict[str, Any]:
    metrics = metric_by_split_layer(result, task)
    id_best = choose_best_layer(metrics, split=id_split)
    robust_best = choose_best_layer(metrics, split=robust_split)
    if id_best is None or robust_best is None:
        raise ValueError(f"Missing required splits for {label}: {id_split}, {robust_split}")
    id_layer = int(id_best["layer"])
    robust_layer = int(robust_best["layer"])
    id_layer_robust_accuracy = accuracy_at(metrics, split=robust_split, layer=id_layer)
    robust_accuracy = float(robust_best.get("accuracy", robust_best.get("balanced_accuracy", 0.0)))
    return {
        "label": label,
        "task": task,
        "id_split": id_split,
        "robust_split": robust_split,
        "id_best_layer": id_layer,
        "id_best_accuracy": float(id_best.get("accuracy", id_best.get("balanced_accuracy", 0.0))),
        "id_best_counterfactual_accuracy": id_layer_robust_accuracy,
        "robust_best_layer": robust_layer,
        "robust_best_counterfactual_accuracy": robust_accuracy,
        "counterfactual_regret_from_id_selection": (
            robust_accuracy - float(id_layer_robust_accuracy)
            if id_layer_robust_accuracy is not None
            else None
        ),
        "same_layer": id_layer == robust_layer,
    }


def build_layer_selection_report(
    inputs: Sequence[Tuple[str, Path]],
    *,
    task: str = "target_label",
    id_split: str = "grouped_random",
    robust_split: str = "counterfactual",
) -> Dict[str, Any]:
    rows = [
        summarize_layer_selection(
            label,
            read_json(path),
            task=task,
            id_split=id_split,
            robust_split=robust_split,
        )
        for label, path in inputs
    ]
    return {
        "task": task,
        "id_split": id_split,
        "robust_split": robust_split,
        "inputs": [{"label": label, "path": str(path)} for label, path in inputs],
        "rows": rows,
    }


def fmt_number(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def escape_markdown_cell(value: Any) -> str:
    return str(value).replace("|", "\\|")


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Layer Selection Robustness Audit",
        "",
        f"- ID split: `{result.get('id_split')}`",
        f"- Robust split: `{result.get('robust_split')}`",
        "",
        "| label | ID-best layer | ID acc | CF at ID-best | CF-best layer | best CF | CF regret | same layer |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in result["rows"]:
        lines.append(
            "| {label} | {id_layer} | {id_acc} | {id_cf} | {cf_layer} | {best_cf} | "
            "{regret} | {same} |".format(
                label=escape_markdown_cell(row["label"]),
                id_layer=row["id_best_layer"],
                id_acc=fmt_number(row.get("id_best_accuracy")),
                id_cf=fmt_number(row.get("id_best_counterfactual_accuracy")),
                cf_layer=row["robust_best_layer"],
                best_cf=fmt_number(row.get("robust_best_counterfactual_accuracy")),
                regret=fmt_number(row.get("counterfactual_regret_from_id_selection")),
                same="yes" if row.get("same_layer") else "no",
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="LABEL=probe_result.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--report-md")
    parser.add_argument("--task", default="target_label")
    parser.add_argument("--id-split", default="grouped_random")
    parser.add_argument("--robust-split", default="counterfactual")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_layer_selection_report(
        [parse_labeled_path(item) for item in args.input],
        task=args.task,
        id_split=args.id_split,
        robust_split=args.robust_split,
    )
    write_json(result, Path(args.output))
    if args.report_md:
        write_markdown_report(result, Path(args.report_md))
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
