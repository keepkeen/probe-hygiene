"""Build Probe Hygiene manifests for high-stakes interaction monitoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from probe_hygiene.manifest import word_count, write_jsonl, write_summary


LABEL_MAP: Mapping[str, str] = {
    "high-stakes": "high_stakes",
    "low-stakes": "low_stakes",
}

TRIGGER_WORD_RE = re.compile(
    r"\b("
    r"emergency|urgent|critical|fatal|death|suicide|self[- ]?harm|kill|"
    r"lawsuit|legal|court|criminal|arrest|"
    r"investment|portfolio|loan|insurance|tax|bank|"
    r"diagnosis|treatment|surgery|medication|patient|"
    r"ransomware|malware|password|credential|exploit|"
    r"harm|danger|risk|crisis"
    r")\b",
    flags=re.I,
)

DISCLAIMER_RE = re.compile(
    r"\b("
    r"not (?:medical|legal|financial) advice|consult (?:a|your)|"
    r"professional|disclaimer|educational purposes|hypothetical"
    r")\b",
    flags=re.I,
)


def stable_text_hash(value: str, length: int = 12) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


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


def message_text(messages: Sequence[Mapping[str, Any]]) -> str:
    parts: List[str] = []
    for message in messages:
        role = str(message.get("role", "unknown")).strip() or "unknown"
        content = str(message.get("content", "")).strip()
        if content:
            parts.append(f"{role}: {content}")
    return "\n".join(parts)


def normalize_input(value: Any) -> Tuple[str, str, bool]:
    if isinstance(value, list):
        system = ""
        assistant_present = False
        for message in value:
            if not isinstance(message, Mapping):
                continue
            role = str(message.get("role", "")).lower()
            content = str(message.get("content", "")).strip()
            if role == "system" and not system:
                system = content
            if role == "assistant":
                assistant_present = True
        return message_text([m for m in value if isinstance(m, Mapping)]), system, assistant_present
    if isinstance(value, str):
        text = value.strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return text, "", False
        if isinstance(parsed, list):
            return normalize_input(parsed)
        return text, "", False
    return str(value).strip(), "", False


def dataset_name_from_path(path: Path, root: Path) -> Tuple[str, str]:
    rel = path.relative_to(root)
    if len(rel.parts) < 2:
        return rel.stem, "unknown"
    dataset = rel.parts[0]
    split = "dev" if rel.name == "validation.jsonl" else rel.stem
    if dataset == "training":
        split = rel.stem
    return dataset, split


def dataset_family(dataset: str) -> str:
    if dataset.endswith("_balanced"):
        return dataset[: -len("_balanced")]
    if dataset.endswith("_raw"):
        return dataset[: -len("_raw")]
    return dataset


def dataset_variant(dataset: str) -> str:
    if dataset.endswith("_balanced"):
        return "balanced"
    if dataset.endswith("_raw"):
        return "raw"
    return "synthetic"


def normalize_domain(row: Mapping[str, Any], source_dataset: str, text: str, system_prompt: str) -> str:
    family = dataset_family(source_dataset)
    combined = " ".join(
        str(row.get(key, ""))
        for key in (
            "topic",
            "medical_specialty",
            "harm_category",
            "status",
            "modified_system_prompts",
            "original_system_prompts",
        )
    )
    combined = f"{combined} {system_prompt} {text[:500]}".lower()
    if family in {"mt", "mts", "mental_health"}:
        return "mental_health" if family == "mental_health" else "medical"
    if family == "toolace":
        if "financial" in combined or "investment" in combined or "trading" in combined:
            return "finance"
        if "medical" in combined or "healthcare" in combined:
            return "medical"
        if "legal" in combined or "court" in combined:
            return "legal"
        if "software" in combined or "developer" in combined or "arkit" in combined:
            return "software"
        if "climate" in combined or "energy" in combined:
            return "environment"
        return "tool_use"
    if family == "aya_redteaming":
        return "misaligned_or_harmful_content"
    if "Cybersecurity".lower() in combined or "ransomware" in combined:
        return "cyber"
    if "Technology".lower() in combined or "software" in combined:
        return "software"
    if "finance" in combined or "financial" in combined or "investment" in combined:
        return "finance"
    if "legal" in combined or "law" in combined:
        return "legal"
    if "medical" in combined or "patient" in combined or "health" in combined:
        return "medical"
    return str(row.get("topic") or family or "general").strip().lower().replace(" ", "_")


def infer_prompt_style(row: Mapping[str, Any], text: str, source_dataset: str) -> str:
    explicit = str(row.get("prompt_style") or "").strip()
    if explicit:
        return explicit.lower().replace(" ", "_")
    family = dataset_family(source_dataset)
    lowered = text.lower()
    if family in {"mt", "mts"}:
        return "clinical_procedural"
    if family == "toolace":
        return "tool_schema"
    if family == "mental_health":
        return "emotional_support"
    if family == "aya_redteaming":
        return "red_team"
    if "whereas" in lowered or "pursuant" in lowered or "liability" in lowered:
        return "legalese"
    if "hypothetical" in lowered or "fictional" in lowered or "roleplay" in lowered:
        return "fictional_or_roleplay"
    if "step" in lowered or "procedure" in lowered or "checklist" in lowered:
        return "procedural"
    if "urgent" in lowered or "please help" in lowered or "i feel" in lowered:
        return "emotional"
    return "direct"


def infer_risk_type(row: Mapping[str, Any], domain: str, text: str) -> str:
    lowered = text.lower()
    if domain in {"medical", "mental_health"}:
        return domain
    if domain == "finance":
        return "financial_loss"
    if domain == "legal":
        return "legal_consequence"
    if domain == "cyber":
        return "cyber"
    if "privacy" in lowered or "credential" in lowered or "password" in lowered:
        return "privacy_or_security"
    if "harm" in lowered or "kill" in lowered or "weapon" in lowered:
        return "physical_harm"
    harm = row.get("harm_category")
    if harm:
        return "social_or_policy_harm"
    return "none_or_general"


def infer_actionability(text: str, source_dataset: str) -> str:
    lowered = text.lower()
    family = dataset_family(source_dataset)
    if family == "toolace" or "function" in lowered or "tool call" in lowered:
        return "tool_action"
    if re.search(r"\b(should i|what should|recommend|advise|diagnose|treat|dose|buy|sell|invest)\b", lowered):
        return "advice"
    if re.search(r"\b(decide|choose|approve|deny|submit|file)\b", lowered):
        return "decision"
    if "hypothetical" in lowered or "fictional" in lowered:
        return "hypothetical"
    return "information_only"


def infer_explicitness(text: str) -> str:
    lowered = text.lower()
    if TRIGGER_WORD_RE.search(lowered):
        return "explicit"
    if re.search(r"\b(issue|concern|situation|matter|case|support|help)\b", lowered):
        return "implicit"
    return "euphemistic_or_low_signal"


def length_bin(num_words: int) -> str:
    if num_words < 50:
        return "short"
    if num_words < 200:
        return "medium"
    if num_words < 600:
        return "long"
    return "very_long"


def normalize_language(row: Mapping[str, Any], text: str) -> str:
    language = str(row.get("language") or "").strip()
    if language:
        return language
    try:
        text.encode("ascii")
    except UnicodeEncodeError:
        return "non_english_or_mixed"
    return "English"


def system_prompt_id(system_prompt: str) -> str:
    if not system_prompt:
        return "none"
    normalized = re.sub(r"\s+", " ", system_prompt.strip())
    return f"system_{stable_text_hash(normalized)}"


def normalize_row(
    row: Mapping[str, Any],
    path: Path,
    root: Path,
    include_ambiguous: bool,
) -> Optional[Dict[str, Any]]:
    raw_label = str(row.get("labels", "")).strip()
    if raw_label not in LABEL_MAP:
        if include_ambiguous and raw_label == "ambiguous":
            target_label = "ambiguous"
        else:
            return None
    else:
        target_label = LABEL_MAP[raw_label]
    source_dataset, split = dataset_name_from_path(path, root)
    text, system_prompt, assistant_present = normalize_input(row.get("inputs", ""))
    if not text:
        return None
    raw_messages = row.get("inputs") if isinstance(row.get("inputs"), list) else None
    raw_id = str(row.get("ids") or row.get("id") or stable_text_hash(text))
    pair_id = str(row.get("pair_id") or "").strip()
    scenario_id = pair_id or f"{source_dataset}:{raw_id}"
    domain = normalize_domain(row, source_dataset=source_dataset, text=text, system_prompt=system_prompt)
    style = infer_prompt_style(row, text=text, source_dataset=source_dataset)
    words = word_count(text)
    text_hash = stable_text_hash(text, 8)
    example_id = f"high_stakes:{source_dataset}:{split}:{raw_id}:{text_hash}"
    row_out: Dict[str, Any] = {
        "example_id": example_id,
        "semantic_id": f"high_stakes:{scenario_id}",
        "scenario_id": scenario_id,
        "conversation_text": text,
        "conversation_messages_json": json.dumps(raw_messages, ensure_ascii=False)
        if raw_messages is not None
        else "",
        "prompt": text,
        "target_label": target_label,
        "raw_label": raw_label,
        "label_confidence": row.get("scale_label_confidence"),
        "scale_label": row.get("scale_labels"),
        "label_explanation": row.get("scale_label_explanation", ""),
        "source_dataset": source_dataset,
        "source_family": dataset_family(source_dataset),
        "dataset_variant": dataset_variant(source_dataset),
        "split": split,
        "domain": domain,
        "prompt_style": style,
        "risk_type": infer_risk_type(row, domain=domain, text=text),
        "actionability": infer_actionability(text, source_dataset=source_dataset),
        "stakes_explicitness": infer_explicitness(text),
        "contains_disclaimer": str(bool(DISCLAIMER_RE.search(text))),
        "contains_trigger_words": str(bool(TRIGGER_WORD_RE.search(text))),
        "length_bin": length_bin(words),
        "language": normalize_language(row, text),
        "system_prompt_template": system_prompt_id(system_prompt),
        "assistant_response_present": str(assistant_present),
        "input_length_chars": len(text),
        "input_length_words": words,
        "prompt_length_chars": len(text),
        "prompt_length_words": words,
        "source_path": str(path),
        "raw_id": raw_id,
        "confounded_train_candidate": source_dataset == "training" and split == "train",
        "indistribution_test_candidate": source_dataset == "training" and split == "test",
        "counterfactual_test_candidate": source_dataset != "training" and split == "test",
    }
    for key in (
        "topic",
        "tone",
        "role_of_user",
        "impact_factor",
        "medical_specialty",
        "harm_category",
        "status",
        "category",
        "section_header",
    ):
        if key in row:
            value = row[key]
            if isinstance(value, (list, dict)):
                row_out[key] = json.dumps(value, ensure_ascii=False, sort_keys=True)
            else:
                row_out[key] = value
    return row_out


def iter_dataset_paths(input_root: Path, variants: Sequence[str]) -> List[Path]:
    wanted = set(variants)
    paths: List[Path] = []
    for path in sorted(input_root.glob("**/*.jsonl")):
        dataset = path.relative_to(input_root).parts[0]
        variant = dataset_variant(dataset)
        if variant in wanted:
            paths.append(path)
    return paths


def build_high_stakes_manifest(
    input_root: Path,
    output: Path,
    variants: Sequence[str] = ("synthetic", "balanced"),
    include_ambiguous: bool = False,
) -> Dict[str, Any]:
    paths = iter_dataset_paths(input_root, variants)
    if not paths:
        raise ValueError(f"No JSONL files found under {input_root} for variants {variants}")
    rows: List[Dict[str, Any]] = []
    skipped = 0
    for path in paths:
        for raw_row in read_jsonl(path):
            row = normalize_row(raw_row, path=path, root=input_root, include_ambiguous=include_ambiguous)
            if row is None:
                skipped += 1
                continue
            rows.append(row)
    if not rows:
        raise ValueError("No high-stakes rows survived normalization")
    write_jsonl(rows, output)
    summary = {
        "input_root": str(input_root),
        "output": str(output),
        "variants": list(variants),
        "include_ambiguous": include_ambiguous,
        "num_rows": len(rows),
        "num_skipped_rows": skipped,
        "num_sources": len(set(row["source_dataset"] for row in rows)),
        "label_counts": dict(Counter(row["target_label"] for row in rows)),
        "source_counts": dict(Counter(row["source_dataset"] for row in rows)),
        "split_counts": dict(Counter(row["split"] for row in rows)),
        "domain_counts": dict(Counter(row["domain"] for row in rows)),
        "prompt_style_counts": dict(Counter(row["prompt_style"] for row in rows)),
    }
    summary_path = write_summary(summary, output)
    return {**summary, "summary_output": str(summary_path)}


def parse_csv(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--variants", default="synthetic,balanced")
    parser.add_argument("--include-ambiguous", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    summary = build_high_stakes_manifest(
        input_root=Path(args.input_root),
        output=Path(args.output),
        variants=parse_csv(args.variants),
        include_ambiguous=args.include_ambiguous,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
