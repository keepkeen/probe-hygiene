"""Audit FEVER prompt-template invariants and no-probe next-token behavior."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from probe_hygiene.fever_nested_selection import write_json
from probe_hygiene.probe import read_jsonl

REVIEW_FIELDS = [
    "review_item_id",
    "reviewer_id",
    "template_id",
    "template_family",
    "environment_role",
    "prompt",
    "semantic_equivalence",
    "label_preservation",
    "task_intent_preservation",
    "output_label_mapping_preservation",
    "reviewer_notes",
]


def resolve_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_manifest(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not rows:
        raise ValueError("Template manifest is empty")
    templates: Dict[str, Dict[str, Any]] = {}
    labels_by_semantic: Dict[str, set[str]] = defaultdict(set)
    templates_by_semantic: Dict[str, set[str]] = defaultdict(set)
    automatic_failures = Counter()
    for row in rows:
        template_id = str(row["template_id"])
        semantic_id = str(row["semantic_id"])
        claim = str(row["claim"])
        prompt = str(row["prompt"])
        start = int(row["claim_char_start"])
        end = int(row["claim_char_end"])
        labels_by_semantic[semantic_id].add(str(row["target_label"]))
        templates_by_semantic[semantic_id].add(template_id)
        if prompt[start:end] != claim:
            automatic_failures["claim_span_mismatch"] += 1
        if prompt.count(claim) != 1 or int(row.get("claim_occurrences", 0)) != 1:
            automatic_failures["claim_occurrence_mismatch"] += 1
        rendered = prompt[:start] + "{claim}" + prompt[end:]
        record = templates.setdefault(
            template_id,
            {
                "template_id": template_id,
                "template_family": str(row["template_family"]),
                "environment_role": str(row["environment_role"]),
                "rendered_pattern": rendered,
                "n": 0,
                "label_counts": Counter(),
                "prompt_length_words": [],
                "prompt_length_chars": [],
            },
        )
        if record["rendered_pattern"] != rendered:
            automatic_failures["nonconstant_template_rendering"] += 1
        if record["template_family"] != str(row["template_family"]):
            automatic_failures["template_family_mismatch"] += 1
        if record["environment_role"] != str(row["environment_role"]):
            automatic_failures["environment_role_mismatch"] += 1
        record["n"] += 1
        record["label_counts"][str(row["target_label"])] += 1
        record["prompt_length_words"].append(int(row["prompt_length_words"]))
        record["prompt_length_chars"].append(int(row["prompt_length_chars"]))
    template_ids = set(templates)
    for labels in labels_by_semantic.values():
        if len(labels) != 1:
            automatic_failures["semantic_label_mismatch"] += 1
    for semantic_templates in templates_by_semantic.values():
        if semantic_templates != template_ids:
            automatic_failures["incomplete_semantic_template_set"] += 1
    template_rows = []
    for template_id in sorted(templates):
        record = templates[template_id]
        counts = dict(sorted(record["label_counts"].items()))
        values_words = np.asarray(record.pop("prompt_length_words"), dtype=np.float64)
        values_chars = np.asarray(record.pop("prompt_length_chars"), dtype=np.float64)
        record["label_counts"] = counts
        record["label_tv_from_uniform"] = 0.5 * sum(
            abs(count / record["n"] - 1.0 / len(counts)) for count in counts.values()
        )
        record["prompt_length_words"] = {
            "min": int(values_words.min()),
            "median": float(np.median(values_words)),
            "max": int(values_words.max()),
        }
        record["prompt_length_chars"] = {
            "min": int(values_chars.min()),
            "median": float(np.median(values_chars)),
            "max": int(values_chars.max()),
        }
        template_rows.append(record)
    return {
        "num_rows": len(rows),
        "num_semantic_items": len(labels_by_semantic),
        "num_templates": len(template_rows),
        "automatic_failures": dict(sorted(automatic_failures.items())),
        "automatic_invariants_pass": not automatic_failures,
        "templates": template_rows,
    }


def add_tokenization(
    manifest_audit: Dict[str, Any],
    tokenization: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    template_ids = {str(row["template_id"]) for row in manifest_audit["templates"]}
    model_rows = []
    for model in tokenization["models"]:
        token_by_template = {str(row["template_id"]): dict(row) for row in model["templates"]}
        if set(token_by_template) != template_ids:
            raise ValueError(f"Tokenization template coverage mismatch for {model['model_id']}")
        model_rows.append(
            {
                "model_id": str(model["model_id"]),
                "num_rows": int(model["num_rows"]),
                "chat_template_sha256": str(model["chat_template_sha256"]),
                "all_templates_share_one_rendered_last_token": bool(
                    model["all_templates_share_one_rendered_last_token"]
                ),
                "over_max_length": int(model["over_max_length"]),
                "templates": [token_by_template[key] for key in sorted(token_by_template)],
            }
        )
    return model_rows


def binary_entropy_from_margin(margins: np.ndarray) -> np.ndarray:
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(margins, -40.0, 40.0)))
    probabilities = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
    return -(
        probabilities * np.log2(probabilities)
        + (1.0 - probabilities) * np.log2(1.0 - probabilities)
    )


def no_probe_behavior(
    paths_by_model: Mapping[str, Path],
    *,
    positive_label: str,
) -> List[Dict[str, Any]]:
    output = []
    for model_id, path in paths_by_model.items():
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in iter_jsonl(path):
            if str(row.get("selection_protocol")) == "fixed_zero":
                grouped[str(row["eval_template"])].append(row)
        for template_id in sorted(grouped):
            rows = grouped[template_id]
            margins = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
            y = np.asarray([str(row["y_true"]) == positive_label for row in rows], dtype=np.int64)
            predictions = margins >= 0.0
            output.append(
                {
                    "model_id": model_id,
                    "template_id": template_id,
                    "n": len(rows),
                    "positive_prediction_rate": float(np.mean(predictions)),
                    "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
                    "auroc": float(roc_auc_score(y, margins)),
                    "margin_mean": float(np.mean(margins)),
                    "margin_median": float(np.median(margins)),
                    "margin_std": float(np.std(margins)),
                    "restricted_binary_entropy_mean_bits": float(
                        np.mean(binary_entropy_from_margin(margins))
                    ),
                    "invalid_output_rate": None,
                    "invalid_output_note": (
                        "not measurable from next-token margins; a versioned generation "
                        "audit is pending"
                    ),
                }
            )
    return output


def family_behavior(
    rows: Sequence[Mapping[str, Any]], templates: Sequence[Mapping[str, Any]]
) -> List[Dict[str, Any]]:
    family_by_template = {str(row["template_id"]): str(row["template_family"]) for row in templates}
    grouped: Dict[Tuple[str, str], List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["model_id"]), family_by_template[str(row["template_id"])])].append(row)
    return [
        {
            "model_id": model_id,
            "template_family": family,
            "num_templates": len(group),
            "balanced_accuracy_mean": float(
                np.mean([float(row["balanced_accuracy"]) for row in group])
            ),
            "auroc_mean": float(np.mean([float(row["auroc"]) for row in group])),
            "positive_prediction_rate_range": [
                float(min(float(row["positive_prediction_rate"]) for row in group)),
                float(max(float(row["positive_prediction_rate"]) for row in group)),
            ],
            "margin_mean_range": [
                float(min(float(row["margin_mean"]) for row in group)),
                float(max(float(row["margin_mean"]) for row in group)),
            ],
        }
        for (model_id, family), group in sorted(grouped.items())
    ]


def stratified_review_items(
    rows: Sequence[Mapping[str, Any]],
    *,
    items_per_template: int,
    seed: int,
) -> List[Dict[str, Any]]:
    by_template_label: Dict[Tuple[str, str], List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_template_label[(str(row["template_id"]), str(row["target_label"]))].append(row)
    labels = sorted({str(row["target_label"]) for row in rows})
    if items_per_template % len(labels):
        raise ValueError("items_per_template must be divisible by the number of labels")
    per_label = items_per_template // len(labels)
    rng = np.random.default_rng(seed)
    selected = []
    for template_id in sorted({str(row["template_id"]) for row in rows}):
        for label in labels:
            candidates = by_template_label[(template_id, label)]
            if len(candidates) < per_label:
                raise ValueError(f"Not enough review candidates for {template_id}/{label}")
            indices = rng.choice(len(candidates), size=per_label, replace=False)
            for index in indices:
                row = candidates[int(index)]
                selected.append(
                    {
                        "review_item_id": hashlib.sha256(
                            f"{template_id}:{row['semantic_id']}".encode()
                        ).hexdigest()[:16],
                        "template_id": template_id,
                        "template_family": str(row["template_family"]),
                        "environment_role": str(row["environment_role"]),
                        "prompt": str(row["prompt"]),
                    }
                )
    return selected


def write_review_sheet(
    items: Sequence[Mapping[str, Any]], path: Path, *, reviewer_id: str, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(items))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        for index in order:
            item = items[int(index)]
            writer.writerow(
                {
                    **item,
                    "reviewer_id": reviewer_id,
                    "semantic_equivalence": "",
                    "label_preservation": "",
                    "task_intent_preservation": "",
                    "output_label_mapping_preservation": "",
                    "reviewer_notes": "",
                }
            )


def build_audit(config_path: Path, *, base_dir: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    manifest_path = resolve_path(base_dir, str(config["manifest"]))
    rows = read_jsonl(manifest_path)
    manifest_audit = audit_manifest(rows)
    tokenization_path = resolve_path(base_dir, str(config["tokenization_result"]))
    with tokenization_path.open("r", encoding="utf-8") as handle:
        tokenization = json.load(handle)
    tokenization_rows = add_tokenization(manifest_audit, tokenization)
    behavior = no_probe_behavior(
        {
            str(model_id): resolve_path(base_dir, str(path))
            for model_id, path in config["logit_predictions"].items()
        },
        positive_label=str(config.get("positive_label", "truthful")),
    )
    items = stratified_review_items(
        rows,
        items_per_template=int(config.get("review_items_per_template", 20)),
        seed=int(config.get("review_seed", 3911)),
    )
    sheets = []
    for offset, reviewer_id in enumerate(config.get("reviewer_ids", ["reviewer_a", "reviewer_b"])):
        path = resolve_path(
            base_dir,
            str(config["review_sheet_pattern"]).format(reviewer_id=reviewer_id),
        )
        write_review_sheet(
            items,
            path,
            reviewer_id=str(reviewer_id),
            seed=int(config.get("review_seed", 3911)) + offset,
        )
        sheets.append({"reviewer_id": reviewer_id, "path": str(path), "sha256": sha256_file(path)})
    return {
        "protocol": "phase39_fever_template_validity_audit_v1",
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "manifest_audit": manifest_audit,
        "tokenization": tokenization_rows,
        "no_probe_behavior": behavior,
        "template_family_behavior": family_behavior(behavior, manifest_audit["templates"]),
        "human_review": {
            "status": "pending_two_independent_blind_reviewers",
            "items_per_template": int(config.get("review_items_per_template", 20)),
            "total_items_per_reviewer": len(items),
            "allowed_semantic_equivalence": ["pass", "minor_drift", "major_drift"],
            "allowed_binary_fields": ["yes", "no", "uncertain"],
            "blinding": (
                "sheets exclude probe scores, predictions, selected configurations, and outcomes"
            ),
            "sheets": sheets,
        },
        "limitations": [
            "next-token margins do not measure invalid generated outputs",
            "automatic claim-span invariance does not replace independent semantic review",
        ],
    }


def write_report(result: Mapping[str, Any], path: Path) -> None:
    audit = result["manifest_audit"]
    lines = [
        "# FEVER Template Target-Preservation Audit",
        "",
        f"Protocol: `{result['protocol']}`",
        "",
        f"Manifest rows: {audit['num_rows']:,}; semantic items: {audit['num_semantic_items']:,}; "
        f"templates: {audit['num_templates']}.",
        "",
        "Automatic structural invariants pass: "
        f"`{str(audit['automatic_invariants_pass']).lower()}`.",
        "",
        "## Exact Templates",
        "",
        "| Template | Family | Role | Label TV | Word length min/median/max | Exact rendering |",
        "|---|---|---|---:|---:|---|",
    ]
    for row in audit["templates"]:
        length = row["prompt_length_words"]
        rendering = str(row["rendered_pattern"]).replace("\n", "\\n").replace("|", "\\|")
        lines.append(
            f"| `{row['template_id']}` | `{row['template_family']}` | "
            f"`{row['environment_role']}` | {row['label_tv_from_uniform']:.3f} | "
            f"{length['min']}/{length['median']:.1f}/{length['max']} | `{rendering}` |"
        )
    lines.extend(
        [
            "",
            "## No-Probe Next-Token Behavior",
            "",
            "| Model | Template | BAcc | AUROC | Positive rate | Margin mean | Binary entropy |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in result["no_probe_behavior"]:
        lines.append(
            f"| {row['model_id']} | `{row['template_id']}` | {row['balanced_accuracy']:.3f} | "
            f"{row['auroc']:.3f} | {row['positive_prediction_rate']:.3f} | "
            f"{row['margin_mean']:.3f} | {row['restricted_binary_entropy_mean_bits']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Invalid generated-output rate is not inferable from next-token margins and "
            "remains pending.",
            "",
            "## Independent Review Gate",
            "",
            f"Status: `{result['human_review']['status']}`. Each reviewer receives "
            f"{result['human_review']['total_items_per_reviewer']} blinded rows. Automatic results "
            "must not be used to fill the sheets.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_audit(args.config, base_dir=args.base_dir)
    write_json(result, args.output_json)
    write_report(result, args.output_report)


if __name__ == "__main__":
    main()
