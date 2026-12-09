"""Audit exact FEVER claim duplicates and contradictory-label sensitivity."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc


def accuracy(rows: Sequence[Mapping[str, Any]]) -> float:
    if not rows:
        raise ValueError("Cannot score empty predictions")
    return sum(str(row["y_true"]) == str(row["y_pred"]) for row in rows) / len(rows)


def build_audit(manifest_path: Path, predictions_path: Path | None = None) -> dict[str, Any]:
    base_rows: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(manifest_path):
        if str(row["template_id"]) != "claim_plain":
            continue
        semantic_id = str(row["semantic_id"])
        if semantic_id in base_rows:
            raise ValueError(f"Duplicate claim_plain row for {semantic_id}")
        base_rows[semantic_id] = row

    by_claim: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in base_rows.values():
        by_claim[str(row["claim"])].append(row)
    duplicate_groups = [rows for rows in by_claim.values() if len(rows) > 1]
    contradictory_groups = [
        rows for rows in duplicate_groups if len({str(row["target_label"]) for row in rows}) > 1
    ]
    contradictory_ids = {
        str(row["semantic_id"]) for group in contradictory_groups for row in group
    }

    result: dict[str, Any] = {
        "protocol": "fever_exact_claim_duplicate_audit_v1",
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "binary_example_count": len(base_rows),
        "unique_exact_claim_count": len(by_claim),
        "duplicate_exact_claim_group_count": len(duplicate_groups),
        "cross_fold_duplicate_group_count": sum(
            len({int(row["semantic_fold"]) for row in group}) > 1
            for group in duplicate_groups
        ),
        "contradictory_label_group_count": len(contradictory_groups),
        "contradictory_item_count": len(contradictory_ids),
        "contradictory_groups": [
            {
                "claim": str(group[0]["claim"]),
                "items": [
                    {
                        "semantic_id": str(row["semantic_id"]),
                        "target_label": str(row["target_label"]),
                        "semantic_fold": int(row["semantic_fold"]),
                    }
                    for row in group
                ],
            }
            for group in contradictory_groups
        ],
    }

    if predictions_path is not None:
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in read_jsonl(predictions_path):
            if str(row.get("run_id")) != "nested":
                continue
            if str(row.get("eval_template")) != "verification_question":
                continue
            protocol = str(row.get("selection_protocol"))
            if protocol in {"id_selected", "mixed_selected"}:
                grouped[(str(row["model_id"]), protocol)].append(row)
        models = sorted({model_id for model_id, _protocol in grouped})
        sensitivity: dict[str, Any] = {}
        for model_id in models:
            model_groups = {
                protocol: grouped[(model_id, protocol)]
                for protocol in ("id_selected", "mixed_selected")
                if (model_id, protocol) in grouped
            }
            if set(model_groups) != {"id_selected", "mixed_selected"}:
                raise ValueError(f"{model_id} is missing nested ID or mixed test-only rows")
            model_sensitivity: dict[str, Any] = {}
            for protocol, rows in sorted(model_groups.items()):
                semantic_ids = [str(row["semantic_id"]) for row in rows]
                if len(semantic_ids) != len(set(semantic_ids)):
                    raise ValueError(
                        f"Duplicate prediction semantic_id for {model_id}/{protocol}"
                    )
                retained = [
                    row
                    for row in rows
                    if str(row["semantic_id"]) not in contradictory_ids
                ]
                model_sensitivity[protocol] = {
                    "all_n": len(rows),
                    "all_accuracy": accuracy(rows),
                    "excluding_contradictions_n": len(retained),
                    "excluding_contradictions_accuracy": accuracy(retained),
                }
            model_sensitivity["mixed_minus_id"] = {
                "all": (
                    model_sensitivity["mixed_selected"]["all_accuracy"]
                    - model_sensitivity["id_selected"]["all_accuracy"]
                ),
                "excluding_contradictions": (
                    model_sensitivity["mixed_selected"][
                        "excluding_contradictions_accuracy"
                    ]
                    - model_sensitivity["id_selected"][
                        "excluding_contradictions_accuracy"
                    ]
                ),
            }
            sensitivity[model_id] = model_sensitivity
        result["predictions"] = str(predictions_path)
        result["predictions_sha256"] = sha256(predictions_path)
        result["test_only_sensitivity"] = sensitivity
    return result


def markdown(result: Mapping[str, Any]) -> str:
    lines = [
        "# FEVER Exact-Claim Duplicate Audit",
        "",
        f"- Binary examples: {result['binary_example_count']:,}",
        f"- Unique exact claim strings: {result['unique_exact_claim_count']:,}",
        f"- Duplicate exact-claim groups: {result['duplicate_exact_claim_group_count']}",
        f"- Duplicate groups spanning folds: {result['cross_fold_duplicate_group_count']}",
        f"- Contradictory-label groups/items: {result['contradictory_label_group_count']} / "
        f"{result['contradictory_item_count']}",
    ]
    sensitivity = result.get("test_only_sensitivity")
    if sensitivity:
        lines.extend(
            [
                "",
                "## Canonical Page-Component Test-Only Sensitivity",
                "",
            ]
        )
        for model_id, model_sensitivity in sorted(sensitivity.items()):
            delta = model_sensitivity["mixed_minus_id"]
            lines.extend(
                [
                    f"- {model_id}, all examples: {100.0 * delta['all']:+.4f} pp",
                    f"- {model_id}, excluding contradictory-label items: "
                    f"{100.0 * delta['excluding_contradictions']:+.4f} pp",
                ]
            )
    lines.extend(["", "## Contradictory Groups", ""])
    for group in result["contradictory_groups"]:
        labels = ", ".join(
            f"{item['semantic_id']}={item['target_label']}" for item in group["items"]
        )
        lines.append(f"- `{group['claim']}`: {labels}")
    return "\n".join(lines) + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--report-md", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    predictions_path = args.predictions.resolve() if args.predictions else None
    result = build_audit(args.manifest.resolve(), predictions_path)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    args.report_md.write_text(markdown(result), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
