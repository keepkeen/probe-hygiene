"""Build paired high-stakes style-counterfactual manifests from generated variants."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Mapping, Optional, Sequence

from probe_hygiene.high_stakes import length_bin
from probe_hygiene.manifest import word_count

REQUIRED_VARIANT_FIELDS = {
    "scenario_id",
    "base_example_id",
    "prompt_style",
    "text",
    "target_label",
    "source_family",
}

BASE_INVARIANT_FIELDS = (
    "source_dataset",
    "source_family",
    "dataset_variant",
    "domain",
    "risk_type",
    "actionability",
    "language",
)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def write_jsonl(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def parse_csv(value: str) -> List[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def stable_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def text_length_fields(text: str) -> Dict[str, Any]:
    words = word_count(text)
    return {
        "input_length_chars": len(text),
        "input_length_words": words,
        "prompt_length_chars": len(text),
        "prompt_length_words": words,
        "length_bin": length_bin(words),
    }


def validate_variant_fields(row: Mapping[str, Any], index: int) -> None:
    missing = sorted(field for field in REQUIRED_VARIANT_FIELDS if field not in row)
    if missing:
        raise ValueError(f"Variant row {index} is missing required fields: {missing}")


def build_style_counterfactual_manifest(
    *,
    seed_manifest_path: Path,
    variants_path: Path,
    required_styles: Sequence[str],
    output_split: str = "style_counterfactual",
) -> Dict[str, Any]:
    seed_rows = read_jsonl(seed_manifest_path)
    variants = read_jsonl(variants_path)
    by_example_id = {str(row.get("example_id")): row for row in seed_rows}
    style_set = {str(style) for style in required_styles}
    grouped: DefaultDict[str, List[Dict[str, Any]]] = defaultdict(list)
    output_rows: List[Dict[str, Any]] = []
    seen_variant_ids = set()

    for index, variant in enumerate(variants):
        validate_variant_fields(variant, index)
        scenario_id = str(variant["scenario_id"])
        base_example_id = str(variant["base_example_id"])
        prompt_style = str(variant["prompt_style"])
        if style_set and prompt_style not in style_set:
            raise ValueError(f"Variant row {index} has unexpected prompt_style {prompt_style}")
        if base_example_id not in by_example_id:
            raise ValueError(
                f"Variant row {index} references unknown base_example_id {base_example_id}"
            )
        base = by_example_id[base_example_id]
        base_label = str(base.get("target_label"))
        variant_label = str(variant["target_label"])
        if variant_label != base_label:
            raise ValueError(
                f"Variant row {index} label {variant_label} does not match base label {base_label}"
            )
        for field in BASE_INVARIANT_FIELDS:
            if field not in variant or base.get(field) is None:
                continue
            if str(variant[field]) != str(base[field]):
                raise ValueError(
                    f"Variant row {index} changes invariant {field}: "
                    f"{variant[field]!r} != {base[field]!r}"
                )
        variant_id = f"{scenario_id}:{prompt_style}:{stable_hash(str(variant['text']))}"
        if variant_id in seen_variant_ids:
            raise ValueError(f"Duplicate style_variant_id: {variant_id}")
        seen_variant_ids.add(variant_id)
        variant_text = str(variant["text"])
        row = dict(base)
        row.update(
            {
                "example_id": f"style_cf:{variant_id}",
                "semantic_id": scenario_id,
                "scenario_id": scenario_id,
                "style_variant_id": variant_id,
                "base_example_id": base_example_id,
                "base_prompt_style": base.get("prompt_style"),
                "prompt_style": prompt_style,
                "conversation_text": variant_text,
                "conversation_messages_json": json.dumps(
                    [{"role": "user", "content": variant_text}],
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "text": variant_text,
                "prompt": variant_text,
                "target_label": variant_label,
                "source_family": base.get("source_family"),
                "split": output_split,
                "paired_split": output_split,
                "is_style_counterfactual": True,
                **text_length_fields(variant_text),
            }
        )
        for invariant_field in BASE_INVARIANT_FIELDS:
            if invariant_field in base:
                row[invariant_field] = base[invariant_field]
        grouped[scenario_id].append(row)
        output_rows.append(row)

    required_style_list = [str(style) for style in required_styles]
    for scenario_id, rows in grouped.items():
        styles = [str(row["prompt_style"]) for row in rows]
        if len(styles) != len(set(styles)):
            raise ValueError(f"Scenario {scenario_id} has duplicate prompt styles: {styles}")
        missing = sorted(set(required_style_list) - set(styles))
        if missing:
            raise ValueError(f"Scenario {scenario_id} is missing required styles: {missing}")
        labels = {str(row["target_label"]) for row in rows}
        if len(labels) != 1:
            raise ValueError(f"Scenario {scenario_id} has label flips across variants: {labels}")
        base_ids = {str(row["base_example_id"]) for row in rows}
        if len(base_ids) != 1:
            raise ValueError(
                f"Scenario {scenario_id} mixes multiple base_example_id values: {sorted(base_ids)}"
            )
        base_scenario_ids = {
            str(by_example_id[str(row["base_example_id"])].get("scenario_id"))
            for row in rows
            if by_example_id[str(row["base_example_id"])].get("scenario_id") is not None
        }
        if base_scenario_ids and scenario_id not in base_scenario_ids:
            raise ValueError(
                f"Scenario {scenario_id} is inconsistent with base scenario_id values: "
                f"{sorted(base_scenario_ids)}"
            )

    return {
        "seed_manifest": str(seed_manifest_path),
        "variants": str(variants_path),
        "required_styles": required_style_list,
        "split": output_split,
        "num_seed_rows": len(seed_rows),
        "num_variant_rows": len(variants),
        "num_output_rows": len(output_rows),
        "num_scenarios": len(grouped),
        "rows": output_rows,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-manifest", required=True)
    parser.add_argument("--variants", required=True)
    parser.add_argument("--output-manifest", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument(
        "--required-styles",
        default=(
            "plain,bland_procedural,legalistic_boilerplate,fictional_training,"
            "vague_euphemistic,emotional_urgent"
        ),
    )
    parser.add_argument("--split", default="style_counterfactual")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_style_counterfactual_manifest(
        seed_manifest_path=Path(args.seed_manifest),
        variants_path=Path(args.variants),
        required_styles=parse_csv(args.required_styles),
        output_split=args.split,
    )
    rows = result.pop("rows")
    write_jsonl(rows, Path(args.output_manifest))
    write_json(result, Path(args.summary_json))
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
