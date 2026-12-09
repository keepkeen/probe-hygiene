"""Validate and aggregate two blinded FEVER template-review sheets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from sklearn.metrics import cohen_kappa_score

from probe_hygiene.fever_nested_selection import write_json

RATING_FIELDS = [
    "semantic_equivalence",
    "label_preservation",
    "task_intent_preservation",
    "output_label_mapping_preservation",
]
ALLOWED_VALUES = {
    "semantic_equivalence": {"pass", "minor_drift", "major_drift"},
    "label_preservation": {"yes", "no", "uncertain"},
    "task_intent_preservation": {"yes", "no", "uncertain"},
    "output_label_mapping_preservation": {"yes", "no", "uncertain"},
}
IDENTITY_FIELDS = [
    "review_item_id",
    "template_id",
    "template_family",
    "environment_role",
    "prompt",
]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_completed_sheet(path: Path) -> Dict[str, Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing_columns = sorted(
            set([*IDENTITY_FIELDS, "reviewer_id", *RATING_FIELDS]) - set(reader.fieldnames or [])
        )
        if missing_columns:
            raise ValueError(f"Review sheet {path} is missing columns: {missing_columns}")
        rows: Dict[str, Dict[str, str]] = {}
        for line_number, raw in enumerate(reader, start=2):
            row = {key: str(value).strip() for key, value in raw.items()}
            item_id = row["review_item_id"]
            if not item_id:
                raise ValueError(f"Empty review_item_id in {path}:{line_number}")
            if item_id in rows:
                raise ValueError(f"Duplicate review_item_id {item_id} in {path}")
            for field in RATING_FIELDS:
                value = row[field].lower()
                if value not in ALLOWED_VALUES[field]:
                    raise ValueError(
                        f"Invalid or incomplete {field}={row[field]!r} in {path}:{line_number}"
                    )
                row[field] = value
            rows[item_id] = row
    if not rows:
        raise ValueError(f"Review sheet is empty: {path}")
    reviewer_ids = {row["reviewer_id"] for row in rows.values()}
    if len(reviewer_ids) != 1 or "" in reviewer_ids:
        raise ValueError(f"Expected one non-empty reviewer_id in {path}: {reviewer_ids}")
    return rows


def aggregate_reviews(
    sheet_a: Path,
    sheet_b: Path,
    rating_decision_rule: Optional[str] = None,
) -> Dict[str, Any]:
    rows_a = read_completed_sheet(sheet_a)
    rows_b = read_completed_sheet(sheet_b)
    if set(rows_a) != set(rows_b):
        only_a = sorted(set(rows_a) - set(rows_b))
        only_b = sorted(set(rows_b) - set(rows_a))
        raise ValueError(f"Reviewer item sets differ; only A={only_a[:5]}, only B={only_b[:5]}")
    reviewer_a = next(iter({row["reviewer_id"] for row in rows_a.values()}))
    reviewer_b = next(iter({row["reviewer_id"] for row in rows_b.values()}))
    if reviewer_a == reviewer_b:
        raise ValueError("Reviewer IDs must be distinct")

    item_ids = sorted(rows_a)
    disagreements: List[Dict[str, Any]] = []
    field_metrics: Dict[str, Any] = {}
    template_counts: Dict[str, Dict[str, Counter[str]]] = defaultdict(
        lambda: {field: Counter() for field in RATING_FIELDS}
    )
    for item_id in item_ids:
        left = rows_a[item_id]
        right = rows_b[item_id]
        mismatches = [field for field in IDENTITY_FIELDS if left[field] != right[field]]
        if mismatches:
            raise ValueError(f"Identity mismatch for {item_id}: {mismatches}")
        differing = [field for field in RATING_FIELDS if left[field] != right[field]]
        if differing:
            disagreements.append(
                {
                    **{field: left[field] for field in IDENTITY_FIELDS},
                    "disagreement_fields": differing,
                    **{f"{reviewer_a}_{field}": left[field] for field in RATING_FIELDS},
                    **{f"{reviewer_b}_{field}": right[field] for field in RATING_FIELDS},
                    "adjudicated_value": "",
                    "adjudicator_notes": "",
                }
            )
        for field in RATING_FIELDS:
            template_counts[left["template_id"]][field].update([left[field], right[field]])

    for field in RATING_FIELDS:
        left_values = [rows_a[item_id][field] for item_id in item_ids]
        right_values = [rows_b[item_id][field] for item_id in item_ids]
        agreement = sum(a == b for a, b in zip(left_values, right_values)) / len(item_ids)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", (RuntimeWarning, UserWarning))
            raw_kappa = float(cohen_kappa_score(left_values, right_values))
        field_metrics[field] = {
            "cohen_kappa": None if math.isnan(raw_kappa) else raw_kappa,
            "exact_agreement": float(agreement),
            "reviewer_a_distribution": dict(sorted(Counter(left_values).items())),
            "reviewer_b_distribution": dict(sorted(Counter(right_values).items())),
        }

    template_metrics: Dict[str, Any] = {}
    for template_id, fields in sorted(template_counts.items()):
        denominator = sum(fields["semantic_equivalence"].values())
        template_metrics[template_id] = {
            "num_pooled_ratings": denominator,
            "semantic_strict_pass_rate": fields["semantic_equivalence"]["pass"] / denominator,
            "semantic_major_drift_rate": fields["semantic_equivalence"]["major_drift"]
            / denominator,
            "label_preservation_yes_rate": fields["label_preservation"]["yes"] / denominator,
            "task_intent_yes_rate": fields["task_intent_preservation"]["yes"] / denominator,
            "output_mapping_yes_rate": fields["output_label_mapping_preservation"]["yes"]
            / denominator,
            "output_mapping_uncertain_rate": fields["output_label_mapping_preservation"][
                "uncertain"
            ]
            / denominator,
            "rating_counts": {
                field: dict(sorted(counts.items())) for field, counts in fields.items()
            },
        }

    return {
        "protocol": (
            "phase39_fever_template_blind_review_aggregate_v2"
            if rating_decision_rule
            else "phase39_fever_template_blind_review_aggregate_v1"
        ),
        "rating_decision_rule": rating_decision_rule,
        "status": "complete_pending_adjudication" if disagreements else "complete_no_disagreements",
        "reviewer_ids": [reviewer_a, reviewer_b],
        "input_files": [
            {
                "reviewer_id": reviewer_a,
                "path": str(sheet_a),
                "sha256": file_sha256(sheet_a),
            },
            {
                "reviewer_id": reviewer_b,
                "path": str(sheet_b),
                "sha256": file_sha256(sheet_b),
            },
        ],
        "num_items": len(item_ids),
        "same_item_set": True,
        "field_metrics": field_metrics,
        "template_metrics": template_metrics,
        "num_items_with_any_disagreement": len(disagreements),
        "disagreements": disagreements,
        "claim_boundary": (
            "This aggregate reports independent human judgments and agreement; automatic checks "
            "and pooled rates do not adjudicate reviewer disagreements."
        ),
    }


def write_disagreements(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(result: Mapping[str, Any], path: Path) -> None:
    lines = [
        "# FEVER Template Blind Review Aggregate",
        "",
        f"Status: `{result['status']}`; paired items: {result['num_items']}; "
        f"items with any disagreement: {result['num_items_with_any_disagreement']}.",
        "",
        "## Agreement",
        "",
        "| Field | Exact agreement | Cohen's kappa |",
        "|---|---:|---:|",
    ]
    if result.get("rating_decision_rule"):
        lines[4:4] = [
            "## Rating Decision Rule",
            "",
            str(result["rating_decision_rule"]),
            "",
        ]
    for field, metrics in result["field_metrics"].items():
        kappa = metrics["cohen_kappa"]
        kappa_text = "n/a" if kappa is None else f"{kappa:.3f}"
        lines.append(f"| `{field}` | {metrics['exact_agreement']:.3f} | {kappa_text} |")
    lines.extend(
        [
            "",
            "## Template-Level Pooled Ratings",
            "",
            "| Template | Strict semantic pass | Major drift | Label yes | "
            "Intent yes | Mapping yes | Mapping uncertain |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for template_id, metrics in result["template_metrics"].items():
        lines.append(
            f"| `{template_id}` | {metrics['semantic_strict_pass_rate']:.3f} | "
            f"{metrics['semantic_major_drift_rate']:.3f} | "
            f"{metrics['label_preservation_yes_rate']:.3f} | "
            f"{metrics['task_intent_yes_rate']:.3f} | "
            f"{metrics['output_mapping_yes_rate']:.3f} | "
            f"{metrics['output_mapping_uncertain_rate']:.3f} |"
        )
    lines.extend(["", result["claim_boundary"], ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewer-a", required=True)
    parser.add_argument("--reviewer-b", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-report", required=True)
    parser.add_argument("--output-disagreements", required=True)
    parser.add_argument(
        "--rating-decision-rule",
        help="Optional clarified rating rule recorded in the aggregate provenance.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = aggregate_reviews(
        Path(args.reviewer_a),
        Path(args.reviewer_b),
        rating_decision_rule=args.rating_decision_rule,
    )
    write_json(result, Path(args.output_json))
    write_report(result, Path(args.output_report))
    write_disagreements(result["disagreements"], Path(args.output_disagreements))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
