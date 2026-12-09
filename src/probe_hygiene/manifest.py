"""Build controlled reasoning-format manifests from cached math datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple


TEMPLATES: Mapping[str, str] = {
    "bare_answer": "{question}\n\nAnswer:",
    "competition_final": (
        "You are solving a math competition problem.\n\n"
        "Problem:\n{question}\n\nGive the final answer only."
    ),
    "exam_solution": (
        "Solve the following exam problem. Show the reasoning briefly, then state the answer.\n\n"
        "{question}"
    ),
    "qa_colon": "Question:\n{question}\n\nWhat is the answer?",
    "proof_request": (
        "Consider the mathematical claim or problem below.\n\n"
        "{question}\n\nProvide a concise solution."
    ),
}


TOP_LEVEL_ALIASES: Mapping[str, str] = {
    "applied mathematics": "Applied Mathematics",
    "algebra": "Algebra",
    "combinatorics": "Combinatorics",
    "discrete mathematics": "Combinatorics",
    "geometry": "Geometry",
    "intermediate algebra": "Algebra",
    "number theory": "Number Theory",
    "prealgebra": "Algebra",
    "precalculus": "Algebra",
    "statistics": "Applied Mathematics",
}


@dataclass(frozen=True)
class BaseExample:
    semantic_id: str
    question: str
    answer: str
    dataset: str
    source: str
    subset: str
    domain_raw: str
    target_label: str
    difficulty: str
    source_path: str


def stable_hash(value: str) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def read_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                yield json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc


def normalize_domain(raw_domain: Any, fallback: str = "Unknown") -> str:
    if raw_domain is None:
        return fallback
    if isinstance(raw_domain, list):
        raw_text = str(raw_domain[0]) if raw_domain else fallback
    else:
        raw_text = str(raw_domain)

    first = raw_text.split("|")[0].strip()
    parts = [part.strip() for part in first.split("->") if part.strip()]
    if parts and parts[0].lower() == "mathematics":
        parts = parts[1:]
    candidate = parts[0] if parts else first
    candidate = candidate.strip()
    return TOP_LEVEL_ALIASES.get(candidate.lower(), candidate or fallback)


def normalize_row(row: Mapping[str, Any], source_path: Path) -> Optional[BaseExample]:
    question = str(row.get("question") or row.get("problem") or "").strip()
    answer = str(row.get("gold_answer") or row.get("answer") or "").strip()
    if not question or not answer:
        return None

    dataset = str(row.get("dataset") or source_path.parent.name or source_path.stem)
    row_id = str(row.get("id") or row.get("unique_id") or stable_hash(question))
    source = str(row.get("source") or dataset)
    subset = str(row.get("subset") or dataset)
    domain_raw = row.get("domain") or row.get("subject") or "Unknown"
    target_label = normalize_domain(domain_raw)
    difficulty = str(row.get("difficulty") or row.get("level") or "Unknown")
    semantic_id = f"{dataset}:{row_id}"
    return BaseExample(
        semantic_id=semantic_id,
        question=question,
        answer=answer,
        dataset=dataset,
        source=source,
        subset=subset,
        domain_raw=json.dumps(domain_raw, ensure_ascii=False)
        if isinstance(domain_raw, (list, dict))
        else str(domain_raw),
        target_label=target_label,
        difficulty=difficulty,
        source_path=str(source_path),
    )


def load_base_examples(paths: Sequence[Path]) -> List[BaseExample]:
    examples: List[BaseExample] = []
    for path in paths:
        for row in read_jsonl(path):
            example = normalize_row(row, path)
            if example is not None:
                examples.append(example)
    return examples


def choose_examples(
    examples: Sequence[BaseExample],
    min_per_label: int,
    max_per_label: Optional[int],
) -> List[BaseExample]:
    by_label: Dict[str, List[BaseExample]] = defaultdict(list)
    for example in examples:
        by_label[example.target_label].append(example)

    selected: List[BaseExample] = []
    for label in sorted(by_label):
        label_examples = sorted(by_label[label], key=lambda item: stable_hash(item.semantic_id))
        if len(label_examples) < min_per_label:
            continue
        if max_per_label is not None:
            label_examples = label_examples[:max_per_label]
        selected.extend(label_examples)
    return sorted(selected, key=lambda item: (item.target_label, stable_hash(item.semantic_id)))


def preferred_templates(labels: Iterable[str], template_ids: Sequence[str]) -> Dict[str, str]:
    unique_labels = sorted(set(labels))
    return {
        label: template_ids[index % len(template_ids)] for index, label in enumerate(unique_labels)
    }


def build_manifest_rows(
    examples: Sequence[BaseExample],
    template_ids: Sequence[str],
    num_folds: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    label_to_template = preferred_templates(
        (example.target_label for example in examples),
        template_ids,
    )
    rows: List[Dict[str, Any]] = []
    for example in examples:
        semantic_fold = stable_hash(example.semantic_id) % num_folds
        preferred_template = label_to_template[example.target_label]
        for template_id in template_ids:
            prompt = TEMPLATES[template_id].format(question=example.question)
            is_preferred = template_id == preferred_template
            row = {
                "example_id": f"{example.semantic_id}::{template_id}",
                "semantic_id": example.semantic_id,
                "target_label": example.target_label,
                "question": example.question,
                "answer": example.answer,
                "prompt": prompt,
                "template_id": template_id,
                "preferred_template_for_label": preferred_template,
                "is_preferred_template": is_preferred,
                "semantic_fold": semantic_fold,
                "base_dataset": example.dataset,
                "dataset_source": example.source,
                "source_family": f"{example.dataset}:{example.subset}",
                "subset": example.subset,
                "domain_raw": example.domain_raw,
                "difficulty": example.difficulty,
                "source_path": example.source_path,
                "option_count": 0,
                "answer_position": None,
                "question_length_chars": len(example.question),
                "question_length_words": word_count(example.question),
                "prompt_length_chars": len(prompt),
                "prompt_length_words": word_count(prompt),
                "answer_length_chars": len(example.answer),
                "answer_length_words": word_count(example.answer),
                "confounded_train_candidate": is_preferred and semantic_fold != num_folds - 1,
                "indistribution_test_candidate": is_preferred and semantic_fold == num_folds - 1,
                "counterfactual_test_candidate": (not is_preferred) and semantic_fold == num_folds - 1,
            }
            rows.append(row)

    summary = {
        "num_base_examples": len(examples),
        "num_manifest_rows": len(rows),
        "num_templates": len(template_ids),
        "templates": list(template_ids),
        "num_folds": num_folds,
        "label_counts_base": dict(Counter(example.target_label for example in examples)),
        "preferred_templates": label_to_template,
        "split_counts": {
            "confounded_train_candidate": sum(row["confounded_train_candidate"] for row in rows),
            "indistribution_test_candidate": sum(row["indistribution_test_candidate"] for row in rows),
            "counterfactual_test_candidate": sum(row["counterfactual_test_candidate"] for row in rows),
        },
    }
    return rows, summary


def write_jsonl(rows: Iterable[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_summary(summary: Mapping[str, Any], output_path: Path) -> Path:
    summary_path = output_path.with_suffix(output_path.suffix + ".summary.json")
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    return summary_path


def build_manifest(
    inputs: Sequence[Path],
    output: Path,
    min_per_label: int = 5,
    max_per_label: Optional[int] = None,
    template_ids: Optional[Sequence[str]] = None,
    num_folds: int = 5,
) -> Dict[str, Any]:
    if num_folds < 2:
        raise ValueError("num_folds must be at least 2")
    templates = list(template_ids or TEMPLATES.keys())
    unknown_templates = sorted(set(templates) - set(TEMPLATES))
    if unknown_templates:
        raise ValueError(f"Unknown template ids: {unknown_templates}")

    base_examples = load_base_examples(inputs)
    selected = choose_examples(base_examples, min_per_label=min_per_label, max_per_label=max_per_label)
    if not selected:
        raise ValueError("No examples survived label filtering")

    rows, summary = build_manifest_rows(selected, templates, num_folds=num_folds)
    write_jsonl(rows, output)
    summary_path = write_summary(summary, output)
    return {**summary, "output": str(output), "summary_output": str(summary_path)}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="Input JSONL dataset path.")
    parser.add_argument("--output", required=True, help="Output canonical JSONL manifest path.")
    parser.add_argument("--min-per-label", type=int, default=5)
    parser.add_argument("--max-per-label", type=int, default=None)
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument(
        "--template",
        action="append",
        choices=sorted(TEMPLATES),
        help="Template id to include. Defaults to all templates.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    summary = build_manifest(
        inputs=[Path(item) for item in args.input],
        output=Path(args.output),
        min_per_label=args.min_per_label,
        max_per_label=args.max_per_label,
        template_ids=args.template,
        num_folds=args.num_folds,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
