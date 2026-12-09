"""Build the frozen evidence-grounded FEVER model-correctness prompt manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from probe_hygiene.activations import sha256_file
from probe_hygiene.fever_nested_selection import write_json, write_jsonl
from probe_hygiene.probe import read_jsonl

TEMPLATES = {
    "evidence_direct": {
        "environment_role": "train_id",
        "pattern": (
            "Evidence:\n{evidence}\n\nClaim: {claim}\n\n"
            "Based only on the evidence, answer with exactly true or false."
        ),
    },
    "evidence_formal": {
        "environment_role": "shift_validation",
        "pattern": (
            "Source excerpts:\n{evidence}\n\nStatement under review: {claim}\n\n"
            "Determine whether the source excerpts support the statement. "
            "Return exactly one label: true or false."
        ),
    },
    "evidence_question": {
        "environment_role": "shift_test",
        "pattern": (
            "Read the evidence below.\n\n{evidence}\n\n"
            "Does this evidence establish that the following claim is true?\n"
            "{claim}\n\nAnswer only true or false."
        ),
    },
}

VERDICT_BY_SOURCE_LABEL = {
    "truthful": "true",
    "true": "true",
    "false": "false",
}


def span_once(text: str, value: str, *, field: str) -> Tuple[int, int]:
    if text.count(value) != 1:
        raise ValueError(f"{field} must occur exactly once in the rendered prompt")
    start = text.index(value)
    return start, start + len(value)


def fold_metadata(path: Path, *, primary_template: str) -> Dict[str, Dict[str, Any]]:
    output: Dict[str, Dict[str, Any]] = {}
    for row in read_jsonl(path):
        if str(row.get("template_id")) != primary_template:
            continue
        semantic_id = str(row["semantic_id"])
        if semantic_id in output:
            raise ValueError(f"Duplicate fold metadata for {semantic_id}")
        output[semantic_id] = {
            "semantic_fold": int(row["semantic_fold"]),
            "page_component": str(row["page_component"]),
            "evidence_wiki_urls": [str(item) for item in row["evidence_wiki_urls"]],
        }
    return output


def build_correctness_manifest(
    *,
    evidence_claims_path: Path,
    fold_manifest_path: Path,
    primary_fold_template: str = "claim_plain",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    claims = read_jsonl(evidence_claims_path)
    folds = fold_metadata(fold_manifest_path, primary_template=primary_fold_template)
    output = []
    for claim_row in claims:
        semantic_id = str(claim_row["semantic_id"])
        if semantic_id not in folds:
            raise ValueError(f"Missing page-component fold for {semantic_id}")
        claim = str(claim_row["claim"])
        evidence = str(claim_row["canonical_evidence_text"])
        source_target_label = str(claim_row["target_label"])
        try:
            target_verdict = VERDICT_BY_SOURCE_LABEL[source_target_label]
        except KeyError as error:
            raise ValueError(f"Unsupported source target label: {source_target_label}") from error
        fold = folds[semantic_id]
        for template_id, template in TEMPLATES.items():
            prompt = str(template["pattern"]).format(claim=claim, evidence=evidence)
            claim_start, claim_end = span_once(prompt, claim, field="claim")
            evidence_start, evidence_end = span_once(prompt, evidence, field="evidence")
            output.append(
                {
                    "example_id": f"{semantic_id}::phase39::{template_id}",
                    "semantic_id": semantic_id,
                    "fever_id": int(claim_row["fever_id"]),
                    "claim": claim,
                    "evidence": evidence,
                    "prompt": prompt,
                    "claim_char_start": claim_start,
                    "claim_char_end": claim_end,
                    "evidence_char_start": evidence_start,
                    "evidence_char_end": evidence_end,
                    "template_id": template_id,
                    "environment_role": str(template["environment_role"]),
                    "semantic_fold": int(fold["semantic_fold"]),
                    "page_component": str(fold["page_component"]),
                    "evidence_wiki_urls": list(fold["evidence_wiki_urls"]),
                    "fever_label": str(claim_row["fever_label"]),
                    "source_target_label": source_target_label,
                    "target_verdict": target_verdict,
                    "correctness_label": None,
                    "correctness_definition": (
                        "assigned only after the frozen model emits a true/false verdict; "
                        "correct iff model_verdict equals target_verdict"
                    ),
                    "prompt_length_words": len(prompt.split()),
                    "evidence_length_words": len(evidence.split()),
                    "claim_length_words": len(claim.split()),
                }
            )
    expected_templates = set(TEMPLATES)
    by_semantic: Dict[str, set[str]] = {}
    for row in output:
        by_semantic.setdefault(str(row["semantic_id"]), set()).add(str(row["template_id"]))
    incomplete = [
        semantic_id for semantic_id, values in by_semantic.items() if values != expected_templates
    ]
    if incomplete:
        raise ValueError(f"Incomplete template coverage for {len(incomplete)} semantic items")
    label_counts = Counter(str(row["target_verdict"]) for row in output)
    fold_counts = Counter(int(row["semantic_fold"]) for row in output)
    summary = {
        "protocol": "phase39_fever_evidence_grounded_correctness_prompts_v1",
        "evidence_claims": str(evidence_claims_path),
        "evidence_claims_sha256": sha256_file(evidence_claims_path),
        "fold_manifest": str(fold_manifest_path),
        "fold_manifest_sha256": sha256_file(fold_manifest_path),
        "num_rows": len(output),
        "num_semantic_items": len(by_semantic),
        "num_templates": len(TEMPLATES),
        "target_verdict_counts": dict(sorted(label_counts.items())),
        "row_counts_by_fold": {str(key): value for key, value in sorted(fold_counts.items())},
        "sampling": "none",
        "templates": [
            {
                "template_id": template_id,
                "environment_role": str(template["environment_role"]),
                "pattern": str(template["pattern"]),
                "pattern_sha256": hashlib.sha256(str(template["pattern"]).encode()).hexdigest(),
            }
            for template_id, template in TEMPLATES.items()
        ],
        "target_definition": "model verdict correctness, not the FEVER SUPPORTS/REFUTES label",
        "representation_plan": ["last prompt token immediately before model verdict"],
    }
    return summary, output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-claims", type=Path, required=True)
    parser.add_argument("--fold-manifest", type=Path, required=True)
    parser.add_argument("--primary-fold-template", default="claim_plain")
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--output-summary", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary, rows = build_correctness_manifest(
        evidence_claims_path=args.evidence_claims,
        fold_manifest_path=args.fold_manifest,
        primary_fold_template=args.primary_fold_template,
    )
    write_jsonl(rows, args.output_manifest)
    summary = {
        **summary,
        "output_manifest": str(args.output_manifest),
        "output_manifest_sha256": sha256_file(args.output_manifest),
    }
    write_json(summary, args.output_summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
