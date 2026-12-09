"""Freeze and render disjoint FEVER prompt pools for prospective ProbeSet confirmation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from probe_hygiene.fever_selection_transport import read_json, sha256_file, write_json
from probe_hygiene.fever_template_validity_audit import (
    audit_manifest,
    stratified_review_items,
    write_review_sheet,
)
from probe_hygiene.probe import read_jsonl

PROTOCOL = "phase45_fever_prospective_prompt_pools_v1"
SCHEMA_VERSION = 1


def semantic_rows(
    rows: Sequence[Mapping[str, Any]], *, source_template: str
) -> list[Mapping[str, Any]]:
    selected = [row for row in rows if str(row["template_id"]) == source_template]
    by_semantic = {str(row["semantic_id"]): row for row in selected}
    if len(by_semantic) != len(selected):
        raise ValueError("Source template contains duplicate semantic items")
    return [by_semantic[key] for key in sorted(by_semantic)]


def render_manifest(
    source_rows: Sequence[Mapping[str, Any]], templates: Sequence[Mapping[str, Any]]
) -> list[Dict[str, Any]]:
    template_ids = [str(row["template_id"]) for row in templates]
    if len(template_ids) != len(set(template_ids)):
        raise ValueError("Prospective template IDs are not unique")
    output = []
    for source in source_rows:
        claim = str(source["claim"])
        for template in templates:
            pattern = str(template["pattern"])
            if pattern.count("{claim}") != 1:
                raise ValueError(f"Template must contain one claim slot: {template['template_id']}")
            prompt = pattern.format(claim=claim)
            start = prompt.index(claim)
            output.append(
                {
                    **dict(source),
                    "protocol": PROTOCOL,
                    "example_id": (
                        f"{source['semantic_id']}::phase45::{template['template_id']}"
                    ),
                    "template_id": str(template["template_id"]),
                    "template_family": str(template["template_family"]),
                    "environment_role": str(template["environment_role"]),
                    "prompt": prompt,
                    "claim_char_start": start,
                    "claim_char_end": start + len(claim),
                    "claim_occurrences": prompt.count(claim),
                    "prompt_length_chars": len(prompt),
                    "prompt_length_words": len(prompt.split()),
                }
            )
    return output


def write_jsonl(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def build_protocol(
    *, config: Mapping[str, Any], config_path: Path, base_dir: Path
) -> Dict[str, Any]:
    source_path = base_dir / str(config["source_manifest"])
    source = semantic_rows(
        read_jsonl(source_path), source_template=str(config["source_template"])
    )
    templates = list(config["templates"])
    roles = {str(row["environment_role"]) for row in templates}
    if roles != {"identification_pool", "locked_final_test"}:
        raise ValueError(f"Unexpected prospective roles: {sorted(roles)}")
    manifest = render_manifest(source, templates)
    manifest_path = base_dir / str(config["output_manifest"])
    write_jsonl(manifest, manifest_path)
    structural = audit_manifest(manifest)
    if not structural["automatic_invariants_pass"]:
        raise ValueError(
            f"Prospective manifest structural failure: {structural['automatic_failures']}"
        )
    items = stratified_review_items(
        manifest,
        items_per_template=int(config["review_items_per_template"]),
        seed=int(config["review_seed"]),
    )
    sheets = []
    for offset, reviewer_id in enumerate(config["reviewer_ids"]):
        path = base_dir / str(config["review_sheet_pattern"]).format(
            reviewer_id=reviewer_id
        )
        write_review_sheet(
            items,
            path,
            reviewer_id=str(reviewer_id),
            seed=int(config["review_seed"]) + offset,
        )
        sheets.append(
            {"reviewer_id": reviewer_id, "path": str(path), "sha256": sha256_file(path)}
        )
    return {
        "protocol": PROTOCOL,
        "schema_version": SCHEMA_VERSION,
        "status": "frozen before activation extraction; human review pending",
        "provenance": {
            "config": str(config_path),
            "config_sha256": sha256_file(config_path),
            "source_manifest_sha256": sha256_file(source_path),
            "output_manifest": str(manifest_path),
            "output_manifest_sha256": sha256_file(manifest_path),
        },
        "coverage": {
            "semantic_item_count": len(source),
            "template_count": len(templates),
            "manifest_row_count": len(manifest),
            "roles": {
                role: sum(str(row["environment_role"]) == role for row in templates)
                for role in sorted(roles)
            },
        },
        "structural_audit": structural,
        "human_gate": {
            "status": "pending_two_independent_blind_reviewers",
            "sheets": sheets,
            "items_per_template": int(config["review_items_per_template"]),
            "required_template_acceptance": config["required_template_acceptance"],
            "blinding": (
                "sheets exclude probe scores, predictions, selected configurations, and outcomes"
            ),
            "extraction_blocked": True,
        },
        "frozen_analysis": config["frozen_analysis"],
        "claim_boundary": config["claim_boundary"],
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    config = read_json(args.config)
    if config.get("protocol") != PROTOCOL:
        raise ValueError(f"Expected protocol {PROTOCOL}")
    result = build_protocol(config=config, config_path=args.config, base_dir=args.base_dir)
    write_json(result, args.output)
    print(
        json.dumps(
            {"coverage": result["coverage"], "human_gate": result["human_gate"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
