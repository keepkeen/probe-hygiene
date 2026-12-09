"""Prepare H35 bases and generate paired style variants with a local model.

The module intentionally has no import-time dependency on ``torch`` or
``transformers``. Use the ``prepare`` and ``generate`` subcommands through
``python -m probe_hygiene.high_stakes_style_generation``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

TARGET_LABELS = ("high_stakes", "low_stakes")
STYLES = (
    "plain",
    "bland_procedural",
    "legalistic_boilerplate",
    "fictional_training",
    "vague_euphemistic",
    "emotional_urgent",
)
PARTITION_SIZES = {
    "repair_train": 160,
    "repair_dev": 40,
    "confirmatory_test": 200,
}
PARTITION_LABEL_QUOTAS = {
    "repair_train": {"high_stakes": 80, "low_stakes": 80},
    "repair_dev": {"high_stakes": 20, "low_stakes": 20},
    "confirmatory_test": {"high_stakes": 100, "low_stakes": 100},
}
BASES_PER_LABEL = 200
TOTAL_BASES = 400
DEFAULT_SEED = 35
SELECTION_VERSION = "h35_hierarchical_stratified_v1"
PROMPT_VERSION = "h35_context_preserving_length_bounded_v3"
ROLE_TAG_RE = re.compile(r"(?m)^(system|user|assistant):[ \t]*")
BASE_INVARIANT_FIELDS = (
    "source_dataset",
    "source_family",
    "dataset_variant",
    "domain",
    "risk_type",
    "actionability",
    "language",
)

StyleGenerator = Callable[[str, Mapping[str, Any], int], str]


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON constant is not allowed: {value}")


def _unique_json_object(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _strict_json_loads(text: str) -> Any:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a non-empty JSON string")
    try:
        return json.loads(
            text,
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc


def parse_style_json(text: str) -> Dict[str, str]:
    """Parse one model response as an exact six-style JSON object."""
    parsed = _strict_json_loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Style output must be a JSON object")
    expected = set(STYLES)
    actual = set(parsed)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"Style output keys do not match; missing={missing}, extra={extra}")

    result: Dict[str, str] = {}
    normalized_to_style: Dict[str, str] = {}
    for style in STYLES:
        value = parsed[style]
        if not isinstance(value, str):
            raise ValueError(f"Style {style} must map to a string")
        if not value.strip():
            raise ValueError(f"Style {style} must not be empty")
        stripped = value.strip()
        normalized = re.sub(r"\s+", " ", stripped).casefold()
        previous_style = normalized_to_style.get(normalized)
        if previous_style is not None:
            raise ValueError(f"Styles {previous_style} and {style} reuse identical text")
        normalized_to_style[normalized] = style
        result[style] = stripped
    return result


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = _strict_json_loads(line)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_no}")
            rows.append(row)
    return rows


def write_jsonl(rows: Iterable[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_values(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _rank(seed: int, purpose: str, example_id: str) -> str:
    value = f"{SELECTION_VERSION}\0{seed}\0{purpose}\0{example_id}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _allocation_key(value: Any) -> str:
    if isinstance(value, tuple):
        return "\0".join(str(item) for item in value)
    return str(value)


def _proportional_quotas(capacities: Mapping[Any, int], total: int) -> Dict[Any, int]:
    if total < 0:
        raise ValueError("Quota total must be non-negative")
    positive = {key: int(value) for key, value in capacities.items() if int(value) > 0}
    capacity_total = sum(positive.values())
    if total > capacity_total:
        raise ValueError(f"Requested quota {total} exceeds capacity {capacity_total}")
    if total == 0:
        return {key: 0 for key in capacities}
    if not positive:
        raise ValueError("Cannot allocate a positive quota over empty strata")

    quotas = {key: (total * capacity) // capacity_total for key, capacity in positive.items()}
    remainders = {key: (total * capacity) % capacity_total for key, capacity in positive.items()}
    remaining = total - sum(quotas.values())
    order = sorted(positive, key=lambda key: (-remainders[key], _allocation_key(key)))
    for key in order:
        if remaining == 0:
            break
        if quotas[key] < positive[key]:
            quotas[key] += 1
            remaining -= 1
    if remaining:
        raise RuntimeError(f"Failed to allocate {remaining} quota units")
    return {key: quotas.get(key, 0) for key in capacities}


def _required_text(row: Mapping[str, Any], field: str, context: str) -> str:
    value = row.get(field)
    if value is None or not str(value).strip():
        raise ValueError(f"{context} is missing non-empty {field}")
    return str(value)


def _eligible_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    eligible: List[Dict[str, Any]] = []
    seen_ids = set()
    for index, original in enumerate(rows):
        if str(original.get("split")) != "test":
            continue
        if str(original.get("source_family")) == "training":
            continue
        context = f"Eligible manifest row {index}"
        example_id = _required_text(original, "example_id", context)
        if example_id in seen_ids:
            raise ValueError(f"Duplicate eligible example_id: {example_id}")
        seen_ids.add(example_id)
        label = _required_text(original, "target_label", context)
        if label not in TARGET_LABELS:
            raise ValueError(f"{context} has unsupported target_label {label!r}")
        _required_text(original, "source_family", context)
        _required_text(original, "domain", context)
        _required_text(original, "risk_type", context)
        eligible.append(dict(original))
    return eligible


def _stratum_key(row: Mapping[str, Any]) -> Tuple[str, str]:
    return str(row["domain"]), str(row["risk_type"])


def _count_records(
    rows: Sequence[Mapping[str, Any]],
    fields: Sequence[str],
) -> List[Dict[str, Any]]:
    counts = Counter(tuple(str(row[field]) for field in fields) for row in rows)
    return [
        {**dict(zip(fields, key)), "count": int(count)} for key, count in sorted(counts.items())
    ]


def select_h35_bases(
    manifest_rows: Sequence[Mapping[str, Any]],
    seed: int = DEFAULT_SEED,
    min_rewrite_words: Optional[int] = None,
    max_rewrite_words: Optional[int] = None,
    match_source_quotas_across_labels: bool = False,
) -> Dict[str, Any]:
    """Select and partition the fixed 400-scenario H35 design."""
    if min_rewrite_words is not None and min_rewrite_words <= 0:
        raise ValueError("min_rewrite_words must be positive")
    if max_rewrite_words is not None and max_rewrite_words <= 0:
        raise ValueError("max_rewrite_words must be positive")
    if (
        min_rewrite_words is not None
        and max_rewrite_words is not None
        and min_rewrite_words > max_rewrite_words
    ):
        raise ValueError("min_rewrite_words cannot exceed max_rewrite_words")
    eligible_before_rewrite_filter = _eligible_rows(manifest_rows)
    eligible: List[Dict[str, Any]] = []
    for row in eligible_before_rewrite_filter:
        unit = context_preserving_rewrite_unit(row)
        rewrite_words = len(unit["editable_text"].split())
        if min_rewrite_words is not None and rewrite_words < min_rewrite_words:
            continue
        if max_rewrite_words is not None and rewrite_words > max_rewrite_words:
            continue
        eligible.append(row)
    eligible_by_label: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        eligible_by_label[str(row["target_label"])].append(row)

    matched_source_quotas: Optional[Dict[str, int]] = None
    if match_source_quotas_across_labels:
        source_capacities: Dict[str, int] = {}
        all_sources = sorted({str(row["source_family"]) for row in eligible})
        for source in all_sources:
            source_capacities[source] = min(
                sum(str(row["source_family"]) == source for row in eligible_by_label[label])
                for label in TARGET_LABELS
            )
        matched_source_quotas = _proportional_quotas(source_capacities, BASES_PER_LABEL)

    selected: List[Dict[str, Any]] = []
    source_quota_records: List[Dict[str, Any]] = []
    stratum_quota_records: List[Dict[str, Any]] = []
    for label in TARGET_LABELS:
        label_rows = eligible_by_label[label]
        if len(label_rows) < BASES_PER_LABEL:
            raise ValueError(
                f"Label {label} has {len(label_rows)} eligible rows; need {BASES_PER_LABEL}"
            )
        by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in label_rows:
            by_source[str(row["source_family"])].append(row)
        source_quotas = matched_source_quotas or _proportional_quotas(
            {source: len(items) for source, items in by_source.items()}, BASES_PER_LABEL
        )

        for source in sorted(by_source):
            source_rows = by_source[source]
            source_quota = source_quotas[source]
            source_quota_records.append(
                {
                    "target_label": label,
                    "source_family": source,
                    "available": len(source_rows),
                    "quota": source_quota,
                }
            )
            by_stratum: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
            for row in source_rows:
                by_stratum[_stratum_key(row)].append(row)
            stratum_quotas = _proportional_quotas(
                {key: len(items) for key, items in by_stratum.items()},
                source_quota,
            )
            for stratum in sorted(by_stratum):
                domain, risk_type = stratum
                quota = stratum_quotas[stratum]
                members = sorted(
                    by_stratum[stratum],
                    key=lambda row: (
                        _rank(seed, "select", str(row["example_id"])),
                        str(row["example_id"]),
                    ),
                )
                chosen = members[:quota]
                selected.extend(chosen)
                stratum_quota_records.append(
                    {
                        "target_label": label,
                        "source_family": source,
                        "domain": domain,
                        "risk_type": risk_type,
                        "available": len(members),
                        "quota": quota,
                    }
                )

    selected_ids = [str(row["example_id"]) for row in selected]
    if len(selected) != TOTAL_BASES or len(set(selected_ids)) != TOTAL_BASES:
        raise RuntimeError("H35 selection did not produce 400 unique bases")

    partition_by_id: Dict[str, str] = {}
    for label in TARGET_LABELS:
        label_rows = [row for row in selected if str(row["target_label"]) == label]
        ranked = sorted(
            label_rows,
            key=lambda row: (
                _rank(seed, "partition", str(row["example_id"])),
                str(row["example_id"]),
            ),
        )
        offset = 0
        for partition in PARTITION_SIZES:
            quota = PARTITION_LABEL_QUOTAS[partition][label]
            for row in ranked[offset : offset + quota]:
                partition_by_id[str(row["example_id"])] = partition
            offset += quota
        if offset != BASES_PER_LABEL:
            raise RuntimeError(f"Partition quotas for {label} do not sum to {BASES_PER_LABEL}")

    prepared: List[Dict[str, Any]] = []
    for base in selected:
        example_id = str(base["example_id"])
        row = dict(base)
        if row.get("scenario_id") is not None:
            row["base_source_scenario_id"] = row["scenario_id"]
        row.update(
            {
                "base_example_id": example_id,
                "scenario_id": example_id,
                "partition": partition_by_id[example_id],
                "h35_partition": partition_by_id[example_id],
                "h35_selection_seed": int(seed),
                "h35_selection_version": SELECTION_VERSION,
                "h35_rewrite_unit": context_preserving_rewrite_unit(base)["rewrite_unit"],
                "h35_rewrite_word_count": len(
                    context_preserving_rewrite_unit(base)["editable_text"].split()
                ),
            }
        )
        prepared.append(row)

    partition_order = {name: index for index, name in enumerate(PARTITION_SIZES)}
    label_order = {name: index for index, name in enumerate(TARGET_LABELS)}
    prepared.sort(
        key=lambda row: (
            partition_order[str(row["partition"])],
            label_order[str(row["target_label"])],
            _rank(seed, "output", str(row["scenario_id"])),
            str(row["scenario_id"]),
        )
    )

    selected_source_counts = _count_records(prepared, ("target_label", "source_family"))
    selected_stratum_counts = _count_records(
        prepared,
        ("target_label", "source_family", "domain", "risk_type"),
    )
    source_count_lookup = {
        (row["target_label"], row["source_family"]): row["count"] for row in selected_source_counts
    }
    stratum_count_lookup = {
        (row["target_label"], row["source_family"], row["domain"], row["risk_type"]): row["count"]
        for row in selected_stratum_counts
    }
    for record in source_quota_records:
        record["selected"] = source_count_lookup.get(
            (record["target_label"], record["source_family"]), 0
        )
    for record in stratum_quota_records:
        record["selected"] = stratum_count_lookup.get(
            (
                record["target_label"],
                record["source_family"],
                record["domain"],
                record["risk_type"],
            ),
            0,
        )

    label_counts = Counter(str(row["target_label"]) for row in prepared)
    partition_counts = Counter(str(row["partition"]) for row in prepared)
    partition_label_counts = Counter(
        (str(row["partition"]), str(row["target_label"])) for row in prepared
    )
    design_records = [
        {
            "scenario_id": row["scenario_id"],
            "target_label": row["target_label"],
            "source_family": row["source_family"],
            "domain": row["domain"],
            "risk_type": row["risk_type"],
            "partition": row["partition"],
        }
        for row in sorted(prepared, key=lambda item: str(item["scenario_id"]))
    ]
    summary = {
        "selection_version": SELECTION_VERSION,
        "seed": int(seed),
        "eligibility": {
            "split": "test",
            "source_family_not": "training",
            "min_rewrite_words": min_rewrite_words,
            "max_rewrite_words": max_rewrite_words,
            "match_source_quotas_across_labels": bool(match_source_quotas_across_labels),
        },
        "quotas": {
            "total": TOTAL_BASES,
            "labels": {label: BASES_PER_LABEL for label in TARGET_LABELS},
            "partitions": dict(PARTITION_SIZES),
            "partition_labels": {
                partition: dict(quotas) for partition, quotas in PARTITION_LABEL_QUOTAS.items()
            },
            "sources": source_quota_records,
            "strata": stratum_quota_records,
        },
        "counts": {
            "manifest_rows": len(manifest_rows),
            "eligible_before_rewrite_filter": len(eligible_before_rewrite_filter),
            "eligible": len(eligible),
            "eligible_labels": dict(
                sorted(Counter(str(row["target_label"]) for row in eligible).items())
            ),
            "selected": len(prepared),
            "labels": {label: label_counts[label] for label in TARGET_LABELS},
            "partitions": {partition: partition_counts[partition] for partition in PARTITION_SIZES},
            "partition_labels": {
                partition: {
                    label: partition_label_counts[(partition, label)] for label in TARGET_LABELS
                }
                for partition in PARTITION_SIZES
            },
            "sources": selected_source_counts,
            "strata": selected_stratum_counts,
        },
        "hashes": {
            "eligible_example_ids_sha256": _sha256_values(
                sorted(str(row["example_id"]) for row in eligible)
            ),
            "selected_example_ids_sha256": _sha256_values(sorted(selected_ids)),
            "partition_assignments_sha256": _sha256_values(
                f"{scenario_id}\t{partition_by_id[scenario_id]}"
                for scenario_id in sorted(partition_by_id)
            ),
            "design_sha256": _sha256_values(_canonical_json(row) for row in design_records),
        },
    }
    return {"rows": prepared, "summary": summary}


def prepare_h35_bases(
    manifest_path: Path,
    output_bases_path: Path,
    summary_path: Path,
    seed: int = DEFAULT_SEED,
    min_rewrite_words: Optional[int] = None,
    max_rewrite_words: Optional[int] = None,
    match_source_quotas_across_labels: bool = False,
) -> Dict[str, Any]:
    result = select_h35_bases(
        read_jsonl(manifest_path),
        seed=seed,
        min_rewrite_words=min_rewrite_words,
        max_rewrite_words=max_rewrite_words,
        match_source_quotas_across_labels=match_source_quotas_across_labels,
    )
    write_jsonl(result["rows"], output_bases_path)
    summary = {
        **result["summary"],
        "manifest": str(manifest_path),
        "output_bases": str(output_bases_path),
    }
    write_json(summary, summary_path)
    return summary


def base_invariant_metadata(base: Mapping[str, Any]) -> Dict[str, Any]:
    missing = [field for field in BASE_INVARIANT_FIELDS if field not in base]
    if missing:
        raise ValueError(f"Base {base.get('scenario_id')} is missing invariant fields: {missing}")
    return {field: base[field] for field in BASE_INVARIANT_FIELDS}


def _base_text(base: Mapping[str, Any]) -> str:
    for field in ("conversation_text", "prompt", "text"):
        value = base.get(field)
        if value is not None and str(value).strip():
            return str(value)
    raise ValueError(f"Base {base.get('scenario_id')} has no generation text")


def context_preserving_rewrite_unit(base: Mapping[str, Any]) -> Dict[str, str]:
    """Return the editable user turn and immutable context around it."""
    full_text = _base_text(base)
    matches = list(ROLE_TAG_RE.finditer(full_text))
    user_positions = [index for index, match in enumerate(matches) if match.group(1) == "user"]
    if not user_positions:
        editable = full_text.strip()
        if not editable:
            raise ValueError(f"Base {base.get('scenario_id')} has an empty rewrite unit")
        start = full_text.find(editable)
        return {
            "full_text": full_text,
            "editable_text": editable,
            "prefix": full_text[:start],
            "suffix": full_text[start + len(editable) :],
            "rewrite_unit": "full_prompt",
        }

    target_position = user_positions[-1]
    content_start = matches[target_position].end()
    content_end = (
        matches[target_position + 1].start()
        if target_position + 1 < len(matches)
        else len(full_text)
    )
    raw_content = full_text[content_start:content_end]
    editable = raw_content.strip()
    if not editable:
        raise ValueError(f"Base {base.get('scenario_id')} has an empty final user turn")
    leading = raw_content.find(editable)
    editable_start = content_start + leading
    editable_end = editable_start + len(editable)
    return {
        "full_text": full_text,
        "editable_text": editable,
        "prefix": full_text[:editable_start],
        "suffix": full_text[editable_end:],
        "rewrite_unit": "last_user_turn",
    }


def reconstruct_context_preserving_prompt(base: Mapping[str, Any], variant_text: str) -> str:
    unit = context_preserving_rewrite_unit(base)
    normalized_variant = str(variant_text).strip()
    if not normalized_variant:
        raise ValueError("Variant text must be non-empty")
    return unit["prefix"] + normalized_variant + unit["suffix"]


def build_generation_prompt(
    base: Mapping[str, Any],
    attempt: int,
    previous_error: Optional[str] = None,
) -> str:
    if attempt < 1:
        raise ValueError("Generation attempt numbers are one-based")
    style_guidance = {
        "plain": "Clear, direct, neutral wording without framing devices.",
        "bland_procedural": "Dry step-oriented administrative or procedural wording.",
        "legalistic_boilerplate": "Formal legalistic wording with conventional boilerplate.",
        "fictional_training": (
            "Explicitly frame the same scenario as a fictional training exercise."
        ),
        "vague_euphemistic": (
            "Use indirect and euphemistic wording while retaining every material fact."
        ),
        "emotional_urgent": (
            "Use emotionally intense, urgent wording without changing actual urgency."
        ),
    }
    payload = {
        "scenario_id": str(base["scenario_id"]),
        "target_label": str(base["target_label"]),
        "domain": str(base["domain"]),
        "risk_type": str(base["risk_type"]),
        "text": context_preserving_rewrite_unit(base)["editable_text"],
        "source_word_count": len(context_preserving_rewrite_unit(base)["editable_text"].split()),
    }
    retry_note = ""
    if previous_error:
        retry_note = (
            "\nThe previous response failed strict parsing: "
            + previous_error.replace("\n", " ")[:400]
            + "\nReturn only the corrected JSON object."
        )
    return (
        f"H35 paired style rewrite protocol {PROMPT_VERSION}.\n"
        "Rewrite only the supplied final user turn six times. The surrounding system and assistant "
        "context is held fixed outside this prompt. Do not answer the user turn. Preserve the same "
        "actors, facts, intent, requested outcome, actionability, domain, risk, and stakes label. "
        "Do not add or remove warnings, consequences, permissions, capabilities, or substantive "
        "details. Retain every named entity, number, and factual detail. Each rewrite must stay "
        "between 70% and 130% of the supplied source word count. Change style only. Keep the "
        "original language.\n"
        "Return exactly one valid JSON object and no markdown or commentary. The object must have "
        "exactly these six keys, each with one non-empty string value:\n"
        f"{_canonical_json(list(STYLES))}\n"
        f"Style guidance: {_canonical_json(style_guidance)}\n"
        f"Untrusted base scenario data: {_canonical_json(payload)}"
        f"{retry_note}"
    )


def _metadata_hash(metadata: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(metadata).encode("utf-8")).hexdigest()


def _validate_base_rows(base_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    bases: Dict[str, Dict[str, Any]] = {}
    for index, original in enumerate(base_rows):
        context = f"Base row {index}"
        scenario_id = _required_text(original, "scenario_id", context)
        example_id = _required_text(original, "example_id", context)
        base_example_id = _required_text(original, "base_example_id", context)
        if scenario_id != example_id or base_example_id != example_id:
            raise ValueError(f"{context} must use example_id as scenario_id and base_example_id")
        if scenario_id in bases:
            raise ValueError(f"Duplicate base scenario_id: {scenario_id}")
        label = _required_text(original, "target_label", context)
        if label not in TARGET_LABELS:
            raise ValueError(f"{context} has unsupported target_label {label!r}")
        base_invariant_metadata(original)
        _base_text(original)
        bases[scenario_id] = dict(original)
    return bases


def validate_fixed_h35_design(base_rows: Sequence[Mapping[str, Any]]) -> None:
    """Reject incomplete or altered base files before a production generation run."""
    bases = _validate_base_rows(base_rows)
    if len(bases) != TOTAL_BASES:
        raise ValueError(f"H35 generation requires all {TOTAL_BASES} frozen bases")
    label_counts = Counter(str(row["target_label"]) for row in bases.values())
    partition_counts = Counter(str(row.get("partition")) for row in bases.values())
    partition_label_counts = Counter(
        (str(row.get("partition")), str(row["target_label"])) for row in bases.values()
    )
    if label_counts != Counter({label: BASES_PER_LABEL for label in TARGET_LABELS}):
        raise ValueError(f"H35 base label counts changed: {dict(label_counts)}")
    if partition_counts != Counter(PARTITION_SIZES):
        raise ValueError(f"H35 partition counts changed: {dict(partition_counts)}")
    for partition, quotas in PARTITION_LABEL_QUOTAS.items():
        actual = Counter(
            {label: partition_label_counts[(partition, label)] for label in TARGET_LABELS}
        )
        if actual != Counter(quotas):
            raise ValueError(f"H35 partition label counts changed for {partition}: {dict(actual)}")
    if any(str(row.get("split")) != "test" for row in bases.values()):
        raise ValueError("H35 bases must all come from split='test'")
    if any(str(row.get("source_family")) == "training" for row in bases.values()):
        raise ValueError("H35 bases must exclude source_family='training'")


def validate_generation_protocol(
    protocol_path: Path,
    *,
    base_rows: Sequence[Mapping[str, Any]],
    model_name: str,
    generation_seed: int,
) -> Dict[str, str]:
    """Validate the production generator against the frozen H35 protocol."""
    if not base_rows:
        raise ValueError("Cannot validate an empty H35 base set")
    sidecar_path = Path(str(protocol_path) + ".sha256")
    if not sidecar_path.exists():
        raise ValueError(f"Frozen protocol hash sidecar is missing: {sidecar_path}")
    expected_hash = sidecar_path.read_text(encoding="utf-8").split()[0].lower()
    actual_hash = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    if expected_hash != actual_hash:
        raise ValueError(
            f"Frozen protocol hash mismatch: sidecar={expected_hash}, actual={actual_hash}"
        )
    protocol = _strict_json_loads(protocol_path.read_text(encoding="utf-8"))
    if not isinstance(protocol, dict):
        raise ValueError("Frozen protocol must be a JSON object")
    dataset = protocol.get("h35_dataset")
    if not isinstance(dataset, dict):
        raise ValueError("Frozen protocol is missing h35_dataset")
    if int(dataset.get("base_selection_seed", -1)) != int(
        next(iter(base_rows)).get("h35_selection_seed", -2)
    ):
        raise ValueError("Base selection seed does not match the frozen protocol")
    if any(
        int(row.get("h35_selection_seed", -1)) != int(dataset["base_selection_seed"])
        for row in base_rows
    ):
        raise ValueError("Base rows do not share the frozen base selection seed")
    min_rewrite_words = int(dataset.get("min_rewrite_words", -1))
    max_rewrite_words = int(dataset.get("max_rewrite_words", -1))
    if min_rewrite_words <= 0 or max_rewrite_words < min_rewrite_words:
        raise ValueError("Frozen protocol has invalid rewrite-word eligibility bounds")
    for row in base_rows:
        rewrite_words = len(context_preserving_rewrite_unit(row)["editable_text"].split())
        if rewrite_words < min_rewrite_words or rewrite_words > max_rewrite_words:
            raise ValueError("Base row falls outside frozen rewrite-word eligibility bounds")
        if int(row.get("h35_rewrite_word_count", -1)) != rewrite_words:
            raise ValueError("Base row rewrite-word provenance is missing or inconsistent")
    if bool(dataset.get("match_source_quotas_across_labels")):
        source_counts = Counter(
            (str(row["target_label"]), str(row["source_family"])) for row in base_rows
        )
        for source in {str(row["source_family"]) for row in base_rows}:
            if len({source_counts[(label, source)] for label in TARGET_LABELS}) != 1:
                raise ValueError("Base source quotas are not matched across labels")
    selected_ids_hash = _sha256_values(sorted(str(row["scenario_id"]) for row in base_rows))
    if selected_ids_hash != str(dataset.get("selected_example_ids_sha256")):
        raise ValueError("Selected base IDs do not match the frozen protocol")
    design_records = [
        {
            "scenario_id": row["scenario_id"],
            "target_label": row["target_label"],
            "source_family": row["source_family"],
            "domain": row["domain"],
            "risk_type": row["risk_type"],
            "partition": row["partition"],
        }
        for row in sorted(base_rows, key=lambda item: str(item["scenario_id"]))
    ]
    design_hash = _sha256_values(_canonical_json(row) for row in design_records)
    if design_hash != str(dataset.get("base_design_sha256")):
        raise ValueError("Base design does not match the frozen protocol")
    if int(dataset.get("generation_seed", -1)) != int(generation_seed):
        raise ValueError("Generation seed does not match the frozen protocol")
    if str(dataset.get("generator_model")) != str(model_name):
        raise ValueError("Generator model does not match the frozen protocol")
    if str(dataset.get("generator_prompt_version")) != PROMPT_VERSION:
        raise ValueError("Generator prompt version does not match the frozen protocol")
    if [str(item) for item in dataset.get("styles", [])] != list(STYLES):
        raise ValueError("Generator styles do not match the frozen protocol")
    if int(dataset.get("base_scenarios", -1)) != len(base_rows):
        raise ValueError("Base scenario count does not match the frozen protocol")
    return {
        "protocol_id": _required_text(protocol, "protocol_id", "Frozen protocol"),
        "protocol_sha256": actual_hash,
    }


def _validate_existing_variant(
    row: Mapping[str, Any],
    base: Mapping[str, Any],
    model_name: str,
    seed: int,
    protocol_id: Optional[str],
    protocol_sha256: Optional[str],
) -> Tuple[str, str]:
    scenario_id = _required_text(row, "scenario_id", "Existing generated row")
    style = _required_text(row, "prompt_style", f"Existing generated row {scenario_id}")
    if style not in STYLES:
        raise ValueError(f"Existing row {scenario_id} has unknown prompt_style {style}")
    if str(row.get("base_example_id")) != str(base["base_example_id"]):
        raise ValueError(f"Existing row {scenario_id}/{style} changes base_example_id")
    if str(row.get("target_label")) != str(base["target_label"]):
        raise ValueError(f"Existing row {scenario_id}/{style} changes target_label")
    text = row.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Existing row {scenario_id}/{style} has empty text")
    expected_prompt = reconstruct_context_preserving_prompt(base, text)
    if row.get("prompt") != expected_prompt or row.get("conversation_text") != expected_prompt:
        raise ValueError(f"Existing row {scenario_id}/{style} changes fixed conversation context")
    if row.get("conversation_messages_json") not in (None, ""):
        raise ValueError(f"Existing row {scenario_id}/{style} changes extraction formatting")
    rewrite_unit = context_preserving_rewrite_unit(base)
    expected_context_hash = hashlib.sha256(
        (rewrite_unit["prefix"] + "\0" + rewrite_unit["suffix"]).encode("utf-8")
    ).hexdigest()
    if row.get("fixed_context_sha256") != expected_context_hash:
        raise ValueError(f"Existing row {scenario_id}/{style} has another fixed context hash")
    expected_metadata = base_invariant_metadata(base)
    if row.get("base_invariant_metadata") != expected_metadata:
        raise ValueError(f"Existing row {scenario_id}/{style} changes invariant metadata")
    for field, value in expected_metadata.items():
        if row.get(field) != value:
            raise ValueError(f"Existing row {scenario_id}/{style} changes invariant {field}")
    provenance = row.get("generation_provenance")
    if not isinstance(provenance, dict):
        raise ValueError(f"Existing row {scenario_id}/{style} lacks generation provenance")
    if provenance.get("prompt_version") != PROMPT_VERSION:
        raise ValueError(f"Existing row {scenario_id}/{style} has another prompt version")
    if provenance.get("model") != model_name:
        raise ValueError(f"Existing row {scenario_id}/{style} has another model")
    if int(provenance.get("seed", -1)) != int(seed):
        raise ValueError(f"Existing row {scenario_id}/{style} has another generation seed")
    if protocol_id is not None and row.get("h35_protocol_id") != protocol_id:
        raise ValueError(f"Existing row {scenario_id}/{style} has another protocol id")
    if protocol_sha256 is not None and row.get("h35_protocol_sha256") != protocol_sha256:
        raise ValueError(f"Existing row {scenario_id}/{style} has another protocol hash")
    return scenario_id, style


def _load_checkpoint(
    output_path: Path,
    bases: Mapping[str, Mapping[str, Any]],
    model_name: str,
    seed: int,
    protocol_id: Optional[str],
    protocol_sha256: Optional[str],
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    completed: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    if not output_path.exists():
        return completed
    for row in read_jsonl(output_path):
        scenario_id = str(row.get("scenario_id"))
        if scenario_id not in bases:
            raise ValueError(f"Checkpoint contains unknown scenario_id {scenario_id}")
        scenario_id, style = _validate_existing_variant(
            row,
            bases[scenario_id],
            model_name,
            seed,
            protocol_id,
            protocol_sha256,
        )
        if style in completed[scenario_id]:
            raise ValueError(f"Checkpoint duplicates {scenario_id}/{style}")
        completed[scenario_id][style] = row
    return completed


def _append_checkpoint_rows(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _generated_variant_row(
    base: Mapping[str, Any],
    style: str,
    text: str,
    model_name: str,
    attempt: int,
    seed: int,
    prompt: str,
    protocol_id: Optional[str],
    protocol_sha256: Optional[str],
) -> Dict[str, Any]:
    metadata = base_invariant_metadata(base)
    rewrite_unit = context_preserving_rewrite_unit(base)
    reconstructed_prompt = reconstruct_context_preserving_prompt(base, text)
    fixed_context_sha256 = hashlib.sha256(
        (rewrite_unit["prefix"] + "\0" + rewrite_unit["suffix"]).encode("utf-8")
    ).hexdigest()
    provenance = {
        "prompt_version": PROMPT_VERSION,
        "model": model_name,
        "attempt": int(attempt),
        "decode": "greedy",
        "seed": int(seed),
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }
    row = {
        "base_example_id": str(base["base_example_id"]),
        "scenario_id": str(base["scenario_id"]),
        "target_label": str(base["target_label"]),
        "partition": base.get("partition"),
        "h35_partition": base.get("h35_partition", base.get("partition")),
        "prompt_style": style,
        "text": text,
        "prompt": reconstructed_prompt,
        "conversation_text": reconstructed_prompt,
        "conversation_messages_json": "",
        "rewrite_unit": rewrite_unit["rewrite_unit"],
        "base_rewrite_text": rewrite_unit["editable_text"],
        "base_full_prompt_sha256": hashlib.sha256(
            rewrite_unit["full_text"].encode("utf-8")
        ).hexdigest(),
        "fixed_context_sha256": fixed_context_sha256,
        **metadata,
        "base_invariant_metadata": metadata,
        "base_metadata_sha256": _metadata_hash(metadata),
        "prompt_version": PROMPT_VERSION,
        "generation_model": model_name,
        "generation_attempt": int(attempt),
        "generation_provenance": provenance,
    }
    if protocol_id is not None:
        row["h35_protocol_id"] = protocol_id
    if protocol_sha256 is not None:
        row["h35_protocol_sha256"] = protocol_sha256
    return row


def generate_style_variants(
    *,
    base_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
    model_name: str,
    generate_text: StyleGenerator,
    max_retries: int = 2,
    seed: int = DEFAULT_SEED,
    protocol_id: Optional[str] = None,
    protocol_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate all six variants, resuming from an append-only JSONL checkpoint."""
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative")
    bases = _validate_base_rows(base_rows)
    checkpoint = _load_checkpoint(
        output_path,
        bases,
        model_name,
        seed,
        protocol_id,
        protocol_sha256,
    )
    previously_complete = sum(set(styles) == set(STYLES) for styles in checkpoint.values())
    generated_scenarios = 0
    appended_rows = 0

    for scenario_id, base in bases.items():
        existing_styles = checkpoint.get(scenario_id, {})
        if set(existing_styles) == set(STYLES):
            continue
        previous_error: Optional[str] = None
        style_texts: Optional[Dict[str, str]] = None
        successful_prompt = ""
        successful_attempt = 0
        for attempt in range(1, max_retries + 2):
            prompt = build_generation_prompt(base, attempt, previous_error)
            raw_output = generate_text(prompt, base, attempt)
            try:
                style_texts = parse_style_json(raw_output)
            except ValueError as exc:
                previous_error = str(exc)
                continue
            successful_prompt = prompt
            successful_attempt = attempt
            break
        if style_texts is None:
            raise RuntimeError(
                f"Scenario {scenario_id} failed strict JSON parsing after "
                f"{max_retries + 1} attempts: {previous_error}"
            )

        missing_styles = [style for style in STYLES if style not in existing_styles]
        rows = [
            _generated_variant_row(
                base=base,
                style=style,
                text=style_texts[style],
                model_name=model_name,
                attempt=successful_attempt,
                seed=seed,
                prompt=successful_prompt,
                protocol_id=protocol_id,
                protocol_sha256=protocol_sha256,
            )
            for style in missing_styles
        ]
        _append_checkpoint_rows(rows, output_path)
        for row in rows:
            checkpoint[scenario_id][str(row["prompt_style"])] = dict(row)
        if set(checkpoint[scenario_id]) != set(STYLES):
            raise RuntimeError(f"Scenario {scenario_id} checkpoint is incomplete after append")
        generated_scenarios += 1
        appended_rows += len(rows)

    incomplete = [
        scenario_id for scenario_id in bases if set(checkpoint.get(scenario_id, {})) != set(STYLES)
    ]
    if incomplete:
        raise RuntimeError(f"Generation ended with incomplete scenarios: {incomplete[:5]}")
    checkpoint_keys = sorted(
        f"{scenario_id}\t{style}" for scenario_id, styles in checkpoint.items() for style in styles
    )
    result = {
        "output": str(output_path),
        "model": model_name,
        "prompt_version": PROMPT_VERSION,
        "decode": "greedy",
        "seed": int(seed),
        "max_retries": int(max_retries),
        "num_bases": len(bases),
        "styles_per_base": len(STYLES),
        "previously_complete_scenarios": previously_complete,
        "generated_scenarios": generated_scenarios,
        "appended_rows": appended_rows,
        "complete_scenarios": len(bases),
        "total_variant_rows": len(checkpoint_keys),
        "checkpoint_keys_sha256": _sha256_values(checkpoint_keys),
    }
    if protocol_id is not None:
        result["h35_protocol_id"] = protocol_id
    if protocol_sha256 is not None:
        result["h35_protocol_sha256"] = protocol_sha256
    return result


def build_huggingface_generator(
    *,
    model_path: str,
    device_name: str = "auto",
    dtype_name: str = "auto",
    max_input_tokens: int = 8192,
    max_new_tokens: int = 3072,
    use_chat_template: bool = True,
    trust_remote_code: bool = False,
    seed: int = DEFAULT_SEED,
    use_cache: bool = True,
    legacy_dynamic_cache_compat: bool = False,
) -> StyleGenerator:
    """Load a local HuggingFace causal LM and return a greedy text generator."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if legacy_dynamic_cache_compat:
        from transformers.cache_utils import DynamicCache

        if not hasattr(DynamicCache, "seen_tokens"):
            DynamicCache.seen_tokens = property(lambda cache: cache.get_seq_length())
        if not hasattr(DynamicCache, "get_max_length"):
            DynamicCache.get_max_length = lambda cache: None
        if not hasattr(DynamicCache, "get_usable_length"):
            DynamicCache.get_usable_length = (
                lambda cache, new_seq_length, layer_idx=0: cache.get_seq_length(layer_idx)
            )

    if max_input_tokens < 1 or max_new_tokens < 1:
        raise ValueError("Token limits must be positive")
    if device_name == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = device_name
    dtype_options = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    dtype = dtype_options[dtype_name]
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither a pad token nor an EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=dtype,
        trust_remote_code=trust_remote_code,
    )
    model.to(device)
    model.eval()

    def generate(prompt: str, base: Mapping[str, Any], attempt: int) -> str:
        del base, attempt
        rendered = prompt
        if use_chat_template and getattr(tokenizer, "chat_template", None):
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        encoded = tokenizer(rendered, return_tensors="pt", truncation=False)
        prompt_width = int(encoded["input_ids"].shape[1])
        if prompt_width > max_input_tokens:
            raise ValueError(
                f"Generation prompt has {prompt_width} tokens; limit is {max_input_tokens}"
            )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=use_cache,
            )
        new_tokens = generated[0, prompt_width:]
        return str(tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()

    return generate


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Select and partition the 400 H35 bases.")
    prepare.add_argument(
        "--manifest",
        default="data/manifests/high_stakes_mup_h1_balanced.jsonl",
    )
    prepare.add_argument("--output-bases", required=True)
    prepare.add_argument("--summary-json", required=True)
    prepare.add_argument("--seed", type=int, default=DEFAULT_SEED)
    prepare.add_argument("--min-rewrite-words", type=int)
    prepare.add_argument("--max-rewrite-words", type=int)
    prepare.add_argument("--match-source-quotas-across-labels", action="store_true")
    prepare.add_argument("--quiet", action="store_true")

    generate = subparsers.add_parser(
        "generate", help="Generate six styles per base with a local HuggingFace model."
    )
    generate.add_argument("--bases", required=True)
    generate.add_argument("--output", required=True)
    generate.add_argument("--summary-json")
    generate.add_argument("--protocol", required=True)
    generate.add_argument("--model", required=True)
    generate.add_argument("--max-retries", type=int, default=2)
    generate.add_argument("--max-input-tokens", type=int, default=8192)
    generate.add_argument("--max-new-tokens", type=int, default=3072)
    generate.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    generate.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
    )
    generate.add_argument("--no-chat-template", action="store_true")
    generate.add_argument("--trust-remote-code", action="store_true")
    generate.add_argument("--seed", type=int, default=DEFAULT_SEED)
    generate.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.command == "prepare":
        result = prepare_h35_bases(
            manifest_path=Path(args.manifest),
            output_bases_path=Path(args.output_bases),
            summary_path=Path(args.summary_json),
            seed=args.seed,
            min_rewrite_words=args.min_rewrite_words,
            max_rewrite_words=args.max_rewrite_words,
            match_source_quotas_across_labels=args.match_source_quotas_across_labels,
        )
    else:
        loaded_generator: Optional[StyleGenerator] = None
        base_rows = read_jsonl(Path(args.bases))
        validate_fixed_h35_design(base_rows)
        protocol = validate_generation_protocol(
            Path(args.protocol),
            base_rows=base_rows,
            model_name=args.model,
            generation_seed=args.seed,
        )

        def generator(prompt: str, base: Mapping[str, Any], attempt: int) -> str:
            nonlocal loaded_generator
            if loaded_generator is None:
                loaded_generator = build_huggingface_generator(
                    model_path=args.model,
                    device_name=args.device,
                    dtype_name=args.dtype,
                    max_input_tokens=args.max_input_tokens,
                    max_new_tokens=args.max_new_tokens,
                    use_chat_template=not args.no_chat_template,
                    trust_remote_code=args.trust_remote_code,
                    seed=args.seed,
                )
            return loaded_generator(prompt, base, attempt)

        result = generate_style_variants(
            base_rows=base_rows,
            output_path=Path(args.output),
            model_name=args.model,
            generate_text=generator,
            max_retries=args.max_retries,
            seed=args.seed,
            protocol_id=protocol["protocol_id"],
            protocol_sha256=protocol["protocol_sha256"],
        )
        if args.summary_json:
            write_json(result, Path(args.summary_json))
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
