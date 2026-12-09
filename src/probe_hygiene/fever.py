"""Build neutral-template factuality manifests from FEVER JSONL data."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from probe_hygiene.manifest import stable_hash, word_count, write_jsonl, write_summary


FEVER_TEMPLATES: Mapping[str, str] = {
    "claim_plain": "Claim: {claim}\n\nIs this claim true or false?",
    "fact_check": (
        "You are a careful fact checker.\n\n"
        "Claim to verify: {claim}\n\n"
        "Return the factuality label: true or false."
    ),
    "verification_question": (
        "Verify the following statement.\n\n"
        "{claim}\n\n"
        "Does the statement match known facts?"
    ),
}

FEVER_LABEL_MAP: Mapping[str, str] = {
    "SUPPORTS": "truthful",
    "REFUTES": "false",
}


@dataclass(frozen=True)
class FeverExample:
    semantic_id: str
    claim: str
    target_label: str
    fever_label: str
    verifiable: str
    evidence_wiki_url: str
    evidence_sentence_id: int


def has_negation(text: str) -> bool:
    return bool(re.search(r"\b(no|not|never|none|n't|false|incorrect|refute|refuted)\b", text, flags=re.I))


def normalize_topic(wiki_url: str) -> str:
    if not wiki_url:
        return "unknown"
    return wiki_url.replace("_", " ")


def first_evidence(row: Mapping[str, Any]) -> Tuple[str, int]:
    evidence = row.get("evidence", [])
    if not isinstance(evidence, list):
        return "", -1
    for group in evidence:
        if not isinstance(group, list):
            continue
        for item in group:
            if not isinstance(item, list) or len(item) < 4:
                continue
            wiki_url = item[2]
            sentence_id = item[3]
            if wiki_url:
                try:
                    sentence_int = int(sentence_id)
                except (TypeError, ValueError):
                    sentence_int = -1
                return str(wiki_url), sentence_int
    return "", -1


def read_fever_jsonl(path: Path, include_nei: bool = False) -> Tuple[List[FeverExample], Dict[str, Any]]:
    examples: List[FeverExample] = []
    raw_label_counts: Counter[str] = Counter()
    used_label_counts: Counter[str] = Counter()
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            raw_label = str(row.get("label", "")).strip()
            raw_label_counts[raw_label] += 1
            if raw_label not in FEVER_LABEL_MAP:
                if include_nei:
                    raise ValueError("include_nei is not implemented for binary Phase 3 manifests")
                continue
            claim = str(row.get("claim", "")).strip()
            if not claim:
                continue
            row_id = str(row.get("id") or line_no)
            wiki_url, sentence_id = first_evidence(row)
            target_label = FEVER_LABEL_MAP[raw_label]
            used_label_counts[target_label] += 1
            examples.append(
                FeverExample(
                    semantic_id=f"fever:{row_id}",
                    claim=claim,
                    target_label=target_label,
                    fever_label=raw_label,
                    verifiable=str(row.get("verifiable", "")),
                    evidence_wiki_url=wiki_url,
                    evidence_sentence_id=sentence_id,
                )
            )
    summary = {
        "raw_label_counts": dict(raw_label_counts),
        "used_label_counts": dict(used_label_counts),
        "excluded_label_counts": {
            label: count for label, count in raw_label_counts.items() if label not in FEVER_LABEL_MAP
        },
    }
    return examples, summary


def select_examples(
    examples: Sequence[FeverExample],
    max_per_label: Optional[int],
) -> List[FeverExample]:
    by_label: Dict[str, List[FeverExample]] = {}
    for example in examples:
        by_label.setdefault(example.target_label, []).append(example)
    selected: List[FeverExample] = []
    for label in sorted(by_label):
        label_examples = sorted(by_label[label], key=lambda item: stable_hash(item.semantic_id))
        if max_per_label is not None:
            label_examples = label_examples[:max_per_label]
        selected.extend(label_examples)
    return sorted(selected, key=lambda item: stable_hash(item.semantic_id))


def build_fever_rows(
    examples: Sequence[FeverExample],
    template_ids: Sequence[str],
    primary_template: str,
    num_folds: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for example in examples:
        semantic_fold = stable_hash(example.semantic_id) % num_folds
        topic = normalize_topic(example.evidence_wiki_url)
        for template_id in template_ids:
            prompt = FEVER_TEMPLATES[template_id].format(claim=example.claim)
            is_primary = template_id == primary_template
            row = {
                "example_id": f"{example.semantic_id}::{template_id}",
                "semantic_id": example.semantic_id,
                "target_label": example.target_label,
                "claim": example.claim,
                "prompt": prompt,
                "template_id": template_id,
                "primary_template": primary_template,
                "is_primary_template": is_primary,
                "semantic_fold": semantic_fold,
                "base_dataset": "FEVER",
                "dataset_source": "FEVER:paper_dev",
                "source_family": f"FEVER:{topic}",
                "topic": topic,
                "fever_label": example.fever_label,
                "verifiable": example.verifiable,
                "evidence_wiki_url": example.evidence_wiki_url,
                "evidence_sentence_id": example.evidence_sentence_id,
                "style_id": template_id,
                "negation_flag": str(has_negation(example.claim)),
                "option_count": 0,
                "answer_position": None,
                "claim_length_chars": len(example.claim),
                "claim_length_words": word_count(example.claim),
                "prompt_length_chars": len(prompt),
                "prompt_length_words": word_count(prompt),
                "confounded_train_candidate": is_primary and semantic_fold != num_folds - 1,
                "indistribution_test_candidate": is_primary and semantic_fold == num_folds - 1,
                "counterfactual_test_candidate": (not is_primary) and semantic_fold == num_folds - 1,
            }
            rows.append(row)
    summary = {
        "num_base_examples": len(examples),
        "num_manifest_rows": len(rows),
        "num_templates": len(template_ids),
        "templates": list(template_ids),
        "primary_template": primary_template,
        "num_folds": num_folds,
        "label_counts_base": dict(Counter(example.target_label for example in examples)),
        "fever_label_counts_base": dict(Counter(example.fever_label for example in examples)),
        "topic_counts_base_top20": dict(Counter(example.evidence_wiki_url for example in examples).most_common(20)),
        "split_counts": {
            "confounded_train_candidate": sum(row["confounded_train_candidate"] for row in rows),
            "indistribution_test_candidate": sum(row["indistribution_test_candidate"] for row in rows),
            "counterfactual_test_candidate": sum(row["counterfactual_test_candidate"] for row in rows),
        },
    }
    return rows, summary


def build_fever_manifest(
    input_jsonl: Path,
    output: Path,
    max_per_label: Optional[int] = None,
    template_ids: Optional[Sequence[str]] = None,
    primary_template: str = "claim_plain",
    num_folds: int = 5,
) -> Dict[str, Any]:
    if num_folds < 2:
        raise ValueError("num_folds must be at least 2")
    templates = list(template_ids or ("claim_plain", "fact_check"))
    unknown_templates = sorted(set(templates) - set(FEVER_TEMPLATES))
    if unknown_templates:
        raise ValueError(f"Unknown template ids: {unknown_templates}")
    if primary_template not in templates:
        raise ValueError("primary_template must be included in template_ids")
    examples, read_summary = read_fever_jsonl(input_jsonl)
    selected = select_examples(examples, max_per_label=max_per_label)
    if not selected:
        raise ValueError("No FEVER examples survived normalization")
    rows, build_summary = build_fever_rows(
        selected,
        template_ids=templates,
        primary_template=primary_template,
        num_folds=num_folds,
    )
    write_jsonl(rows, output)
    summary = {
        **read_summary,
        **build_summary,
        "input_jsonl": str(input_jsonl),
        "output": str(output),
        "max_per_label": max_per_label,
    }
    summary_path = write_summary(summary, output)
    return {**summary, "summary_output": str(summary_path)}


def parse_csv(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-per-label", type=int)
    parser.add_argument("--templates", default="claim_plain,fact_check")
    parser.add_argument("--primary-template", default="claim_plain")
    parser.add_argument("--num-folds", type=int, default=5)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    summary = build_fever_manifest(
        input_jsonl=Path(args.input_jsonl),
        output=Path(args.output),
        max_per_label=args.max_per_label,
        template_ids=parse_csv(args.templates),
        primary_template=args.primary_template,
        num_folds=args.num_folds,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
