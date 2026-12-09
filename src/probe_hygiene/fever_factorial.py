"""Build the frozen FEVER template/readout factorial manifest."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from probe_hygiene.manifest import stable_hash, word_count, write_jsonl, write_summary
from probe_hygiene.probe import read_jsonl

COMMON_SUFFIX = "\n\nAnswer with true or false."
COMMON_PREFIX = "Evaluate this claim:\n\n"

TEMPLATE_SPECS: Mapping[str, Mapping[str, str]] = {
    "original_claim_plain": {
        "pattern": "Claim: {claim}\n\nIs this claim true or false?",
        "family": "original_continuity",
        "role": "train_id",
    },
    "original_fact_check": {
        "pattern": (
            "You are a careful fact checker.\n\n"
            "Claim to verify: {claim}\n\n"
            "Return the factuality label: true or false."
        ),
        "family": "original_continuity",
        "role": "continuity_test",
    },
    "original_verification_question": {
        "pattern": (
            "Verify the following statement.\n\n{claim}\n\nDoes the statement match known facts?"
        ),
        "family": "original_continuity",
        "role": "continuity_test",
    },
    "pv_direct": {
        "pattern": "Review this claim:\n\n{claim}" + COMMON_SUFFIX,
        "family": "prefix_varying_suffix_matched",
        "role": "shift_test",
    },
    "pv_fact_check": {
        "pattern": "Fact-check the following statement:\n\n{claim}" + COMMON_SUFFIX,
        "family": "prefix_varying_suffix_matched",
        "role": "shift_validation",
    },
    "pv_verification": {
        "pattern": "Assess the factual status of this statement:\n\n{claim}" + COMMON_SUFFIX,
        "family": "prefix_varying_suffix_matched",
        "role": "shift_test",
    },
    "pv_formal": {
        "pattern": "Determine whether the following assertion is supported:\n\n{claim}"
        + COMMON_SUFFIX,
        "family": "prefix_varying_suffix_matched",
        "role": "shift_test",
    },
    "sv_answer": {
        "pattern": COMMON_PREFIX + "{claim}\n\nAnswer with true or false.",
        "family": "suffix_varying_prefix_matched",
        "role": "shift_test",
    },
    "sv_binary": {
        "pattern": COMMON_PREFIX + "{claim}\n\nGive the binary label: true or false.",
        "family": "suffix_varying_prefix_matched",
        "role": "shift_validation",
    },
    "sv_question": {
        "pattern": COMMON_PREFIX + "{claim}\n\nIs the claim true or false?",
        "family": "suffix_varying_prefix_matched",
        "role": "shift_test",
    },
    "sv_verdict": {
        "pattern": COMMON_PREFIX + "{claim}\n\nReturn only the factuality verdict: true or false.",
        "family": "suffix_varying_prefix_matched",
        "role": "shift_test",
    },
    "independent_concise": {
        "pattern": "{claim}\n\nTrue or false?",
        "family": "independent_human",
        "role": "shift_test",
    },
    "independent_formal": {
        "pattern": (
            "Consider the proposition below and classify its factual status.\n\n"
            "Proposition: {claim}\n\n"
            "Provide one label, true or false, without an explanation."
        ),
        "family": "independent_human",
        "role": "shift_validation",
    },
}


def render_template(template_id: str, claim: str) -> Tuple[str, int, int]:
    spec = TEMPLATE_SPECS[template_id]
    marker = "{claim}"
    pattern = str(spec["pattern"])
    if pattern.count(marker) != 1:
        raise ValueError(f"Template {template_id} must contain exactly one claim marker")
    prefix, suffix = pattern.split(marker)
    prompt = prefix + claim + suffix
    start = len(prefix)
    end = start + len(claim)
    if prompt[start:end] != claim:
        raise ValueError(f"Claim span reconstruction failed for {template_id}")
    return prompt, start, end


def primary_source_rows(rows: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    selected: Dict[str, Mapping[str, Any]] = {}
    for row in rows:
        template = str(row.get("template_id", ""))
        if template not in {"claim_plain", "original_claim_plain"}:
            continue
        semantic_id = str(row.get("semantic_id", ""))
        if not semantic_id:
            raise ValueError("Source row is missing semantic_id")
        if semantic_id in selected:
            raise ValueError(f"Duplicate primary source row for {semantic_id}")
        selected[semantic_id] = row
    if not selected:
        raise ValueError("No claim_plain source rows found")
    return [selected[key] for key in sorted(selected, key=stable_hash)]


def build_factorial_rows(
    source_rows: Sequence[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    bases = primary_source_rows(source_rows)
    output: List[Dict[str, Any]] = []
    for base in bases:
        semantic_id = str(base["semantic_id"])
        claim = str(base["claim"])
        for template_id, spec in TEMPLATE_SPECS.items():
            prompt, claim_start, claim_end = render_template(template_id, claim)
            row = dict(base)
            row.update(
                {
                    "example_id": f"{semantic_id}::phase38::{template_id}",
                    "prompt": prompt,
                    "template_id": template_id,
                    "style_id": template_id,
                    "template_family": str(spec["family"]),
                    "environment_role": str(spec["role"]),
                    "template_protocol": "phase38_fever_factorial_v1",
                    "claim_char_start": int(claim_start),
                    "claim_char_end": int(claim_end),
                    "claim_occurrences": int(prompt.count(claim)),
                    "prompt_length_chars": len(prompt),
                    "prompt_length_words": word_count(prompt),
                    "is_primary_template": str(spec["role"]) == "train_id",
                    "primary_template": "original_claim_plain",
                    "confounded_train_candidate": str(spec["role"]) == "train_id",
                    "indistribution_test_candidate": False,
                    "counterfactual_test_candidate": str(spec["role"]) != "train_id",
                }
            )
            output.append(row)
    role_counts = Counter(str(row["environment_role"]) for row in output)
    family_counts = Counter(str(row["template_family"]) for row in output)
    summary = {
        "protocol": "phase38_fever_factorial_v1",
        "num_base_examples": len(bases),
        "num_templates": len(TEMPLATE_SPECS),
        "num_rows": len(output),
        "templates": {
            template_id: {
                **dict(spec),
                "example_prompt": render_template(template_id, "EXAMPLE CLAIM.")[0],
            }
            for template_id, spec in TEMPLATE_SPECS.items()
        },
        "role_counts": dict(role_counts),
        "family_counts": dict(family_counts),
        "label_counts_base": dict(Counter(str(row["target_label"]) for row in bases)),
        "fold_counts_base": dict(Counter(str(row["semantic_fold"]) for row in bases)),
        "claim_span_validation": {
            "all_spans_exact": all(
                str(row["prompt"])[int(row["claim_char_start"]) : int(row["claim_char_end"])]
                == str(row["claim"])
                for row in output
            ),
            "rows_with_nonunique_claim_text": sum(
                int(row["claim_occurrences"]) != 1 for row in output
            ),
        },
        "selection_boundary": {
            "train_id": [
                template_id
                for template_id, spec in TEMPLATE_SPECS.items()
                if spec["role"] == "train_id"
            ],
            "shift_validation": [
                template_id
                for template_id, spec in TEMPLATE_SPECS.items()
                if spec["role"] == "shift_validation"
            ],
            "test_only": [
                template_id
                for template_id, spec in TEMPLATE_SPECS.items()
                if spec["role"] in {"continuity_test", "shift_test"}
            ],
        },
    }
    return output, summary


def build_factorial_manifest(source_metadata: Path, output: Path) -> Dict[str, Any]:
    rows, summary = build_factorial_rows(read_jsonl(source_metadata))
    write_jsonl(rows, output)
    complete = {
        **summary,
        "source_metadata": str(source_metadata),
        "output": str(output),
    }
    summary_path = write_summary(complete, output)
    return {**complete, "summary_output": str(summary_path)}


def write_template_report(summary: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 38 Frozen FEVER Template Factorial",
        "",
        "The target is binary claim-only FEVER SUPPORTS-versus-REFUTES label prediction.",
        "No evidence sentence or Wikipedia page text is supplied to the model.",
        "",
        "| template | family | role | exact prompt with `{claim}` marker |",
        "| --- | --- | --- | --- |",
    ]
    for template_id, spec in summary["templates"].items():
        prompt = str(spec["pattern"]).replace("\n", "\\n").replace("|", "\\|")
        lines.append(f"| `{template_id}` | {spec['family']} | {spec['role']} | `{prompt}` |")
    lines.extend(
        [
            "",
            "Selection boundary:",
            "",
            f"- ID training: {summary['selection_boundary']['train_id']}",
            f"- Shift validation: {summary['selection_boundary']['shift_validation']}",
            f"- Test only: {summary['selection_boundary']['test_only']}",
            "- Pooling/readout and layer may be selected only with ID/shift-validation rows.",
            "- Test-only templates cannot participate in configuration selection or tie-breaking.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report-md")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_factorial_manifest(Path(args.source_metadata), Path(args.output))
    if args.report_md:
        write_template_report(result, Path(args.report_md))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
