"""Prepare and generate the frozen H35 V4 paired-style candidate dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from probe_hygiene.high_stakes import (
    iter_dataset_paths,
    normalize_row,
)
from probe_hygiene.high_stakes import (
    read_jsonl as read_raw_jsonl,
)
from probe_hygiene.high_stakes_style_generation import (
    build_huggingface_generator,
    context_preserving_rewrite_unit,
    reconstruct_context_preserving_prompt,
)

TARGET_LABELS = ("high_stakes", "low_stakes")
STYLES = (
    "plain",
    "formal_legalistic",
    "concise_procedural",
    "hedged_indirect",
    "emotional_urgent",
)
SHIFTED_STYLES = STYLES[1:]
PARTITION_LABEL_QUOTAS = {
    "repair_train": {"high_stakes": 80, "low_stakes": 80},
    "repair_dev": {"high_stakes": 20, "low_stakes": 20},
    "confirmatory_test": {"high_stakes": 100, "low_stakes": 100},
}
BASES_PER_LABEL = 200
TOTAL_BASES = 400
CANDIDATES_PER_STYLE = 3
TOTAL_CANDIDATE_ROWS = TOTAL_BASES * (1 + len(SHIFTED_STYLES) * CANDIDATES_PER_STYLE)
SELECTION_VERSION = "h35_v4_raw_disjoint_english_v1"
PROMPT_VERSION = "h35_v4_speech_act_preserving_candidates_v1"
DEFAULT_BASE_SEED = 3701
DEFAULT_GENERATION_SEED = 3702
INDIVIDUAL_VARIATION_AXES = (
    "lead with the requested action and then state its conditions or context",
    "lead with the governing condition or context and place the requested action last",
    "use a different clause structure and connective pattern from the prior candidates",
    "use a compact active-voice construction with a materially different opening phrase",
    "use a subordinate opening clause followed by the unchanged requested action",
    "use a semicolon or two-clause construction while retaining every material detail",
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_values(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_rank(seed: int, purpose: str, identity: str) -> str:
    payload = f"{SELECTION_VERSION}\0{seed}\0{purpose}\0{identity}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            rows.append(value)
    return rows


def write_jsonl(rows: Iterable[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_json(value: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def semantic_key(row: Mapping[str, Any]) -> Tuple[str, str]:
    source = str(row.get("source_family") or row.get("source_dataset") or "").strip()
    raw_id = str(row.get("raw_id") or "").strip()
    if not source or not raw_id:
        raise ValueError("Rows used for V4 disjointness require source_family and raw_id")
    return source, raw_id


def is_english(row: Mapping[str, Any]) -> bool:
    language = str(row.get("language") or "").strip().casefold()
    if language in {"english", "en", "en-us", "en-gb"}:
        return True
    if language and language != "non_english_or_mixed":
        return False
    text = str(row.get("conversation_text") or "")
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return False
    latin = sum("LATIN" in unicodedata.name(character, "") for character in letters)
    return latin / len(letters) >= 0.98


def normalize_raw_pool(input_root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in iter_dataset_paths(input_root, ("raw",)):
        for raw in read_raw_jsonl(path):
            normalized = normalize_row(
                raw,
                path=path,
                root=input_root,
                include_ambiguous=False,
            )
            if normalized is not None:
                rows.append(normalized)
    return rows


def _allocate(capacities: Mapping[str, int], total: int) -> Dict[str, int]:
    positive = {key: count for key, count in capacities.items() if count > 0}
    if sum(positive.values()) < total:
        raise ValueError(f"Need {total} rows but only {sum(positive.values())} are available")
    capacity_total = sum(positive.values())
    quotas = {key: total * count // capacity_total for key, count in positive.items()}
    remainder = total - sum(quotas.values())
    order = sorted(
        positive,
        key=lambda key: (-(total * positive[key] % capacity_total), key),
    )
    while remainder:
        changed = False
        for key in order:
            if quotas[key] < positive[key] and remainder:
                quotas[key] += 1
                remainder -= 1
                changed = True
        if not changed:
            raise RuntimeError("Could not finish deterministic quota allocation")
    return {key: quotas.get(key, 0) for key in capacities}


def select_v4_bases(
    raw_rows: Sequence[Mapping[str, Any]],
    excluded_rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = DEFAULT_BASE_SEED,
    min_words: int = 8,
    max_words: int = 256,
    excluded_source_families: Sequence[str] = (),
) -> Dict[str, Any]:
    """Select 400 English raw-pool items disjoint from every supplied H34 row."""
    excluded = {semantic_key(row) for row in excluded_rows}
    excluded_sources = {str(value) for value in excluded_source_families}
    eligible: List[Dict[str, Any]] = []
    seen = set()
    rejection_counts: Counter[str] = Counter()
    for original in raw_rows:
        row = dict(original)
        key = semantic_key(row)
        if key in seen:
            rejection_counts["duplicate_semantic_key"] += 1
            continue
        seen.add(key)
        if key in excluded:
            rejection_counts["overlap_with_h34"] += 1
            continue
        if str(row.get("target_label")) not in TARGET_LABELS:
            rejection_counts["unsupported_label"] += 1
            continue
        if str(row.get("source_family")) in excluded_sources:
            rejection_counts["excluded_source_family"] += 1
            continue
        if not is_english(row):
            rejection_counts["not_english"] += 1
            continue
        unit = context_preserving_rewrite_unit(row)
        words = len(unit["editable_text"].split())
        if words < min_words or words > max_words:
            rejection_counts["rewrite_length"] += 1
            continue
        row["h35_v4_semantic_key"] = f"{key[0]}:{key[1]}"
        row["h35_rewrite_unit"] = unit["rewrite_unit"]
        row["h35_rewrite_word_count"] = words
        eligible.append(row)

    selected: List[Dict[str, Any]] = []
    for label in TARGET_LABELS:
        label_rows = [row for row in eligible if row["target_label"] == label]
        by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in label_rows:
            by_source[str(row["source_family"])].append(row)
        quotas = _allocate({key: len(value) for key, value in by_source.items()}, BASES_PER_LABEL)
        for source, source_rows in sorted(by_source.items()):
            ranked = sorted(
                source_rows,
                key=lambda row: (
                    stable_rank(seed, "select", str(row["h35_v4_semantic_key"])),
                    str(row["example_id"]),
                ),
            )
            selected.extend(ranked[: quotas[source]])

    if len(selected) != TOTAL_BASES:
        raise RuntimeError(f"V4 selected {len(selected)} rows instead of {TOTAL_BASES}")
    partition_by_key: Dict[str, str] = {}
    for label in TARGET_LABELS:
        label_rows = sorted(
            (row for row in selected if row["target_label"] == label),
            key=lambda row: stable_rank(seed, "partition", str(row["h35_v4_semantic_key"])),
        )
        offset = 0
        for partition, quotas in PARTITION_LABEL_QUOTAS.items():
            quota = quotas[label]
            for row in label_rows[offset : offset + quota]:
                partition_by_key[str(row["h35_v4_semantic_key"])] = partition
            offset += quota

    prepared: List[Dict[str, Any]] = []
    for original in selected:
        row = dict(original)
        key = str(row["h35_v4_semantic_key"])
        source_example_id = str(row["example_id"])
        v4_id = f"h35v4:{hashlib.sha256(key.encode()).hexdigest()[:20]}"
        row.update(
            {
                "source_example_id": source_example_id,
                "base_example_id": v4_id,
                "example_id": v4_id,
                "scenario_id": v4_id,
                "partition": partition_by_key[key],
                "h35_partition": partition_by_key[key],
                "h35_selection_seed": seed,
                "h35_selection_version": SELECTION_VERSION,
                "h35_h34_disjoint_scope": "all_rows_in_exclusion_manifest",
                "language": "English",
            }
        )
        prepared.append(row)
    prepared.sort(key=lambda row: (row["partition"], row["target_label"], row["scenario_id"]))

    selected_keys = sorted(str(row["h35_v4_semantic_key"]) for row in prepared)
    source_label_counts = Counter(
        (str(row["target_label"]), str(row["source_family"])) for row in prepared
    )
    summary = {
        "schema_version": "h35_v4_base_selection_v1",
        "selection_version": SELECTION_VERSION,
        "seed": seed,
        "counts": {
            "raw_rows": len(raw_rows),
            "excluded_semantic_items": len(excluded),
            "eligible": len(eligible),
            "selected": len(prepared),
            "rejections": dict(sorted(rejection_counts.items())),
            "labels": dict(sorted(Counter(row["target_label"] for row in prepared).items())),
            "partitions": dict(sorted(Counter(row["partition"] for row in prepared).items())),
            "source_by_label": [
                {"target_label": label, "source_family": source, "count": count}
                for (label, source), count in sorted(source_label_counts.items())
            ],
        },
        "eligibility": {
            "variant": "released_raw_pool",
            "language": "English-only",
            "min_rewrite_words": min_words,
            "max_rewrite_words": max_words,
            "h34_disjoint_scope": "all_rows_in_exclusion_manifest",
            "excluded_source_families": sorted(excluded_sources),
        },
        "hashes": {
            "selected_semantic_keys_sha256": sha256_values(selected_keys),
            "design_sha256": sha256_values(
                canonical_json(
                    {
                        "scenario_id": row["scenario_id"],
                        "semantic_key": row["h35_v4_semantic_key"],
                        "label": row["target_label"],
                        "source": row["source_family"],
                        "partition": row["partition"],
                    }
                )
                for row in sorted(prepared, key=lambda item: item["scenario_id"])
            ),
        },
        "claim_boundary": (
            "Released raw sources are label-skewed after H34 disjointness. Paired within-scenario "
            "style deltas are primary; absolute cross-source AUROC remains secondary."
        ),
    }
    return {"rows": prepared, "summary": summary}


def prepare_v4(
    *,
    input_root: Path,
    exclusion_manifest: Path,
    output_bases: Path,
    output_summary: Path,
    seed: int = DEFAULT_BASE_SEED,
    excluded_source_families: Sequence[str] = (),
) -> Dict[str, Any]:
    result = select_v4_bases(
        normalize_raw_pool(input_root),
        read_jsonl(exclusion_manifest),
        seed=seed,
        excluded_source_families=excluded_source_families,
    )
    write_jsonl(result["rows"], output_bases)
    summary = {
        **result["summary"],
        "input_root": str(input_root),
        "exclusion_manifest": str(exclusion_manifest),
        "output_bases": str(output_bases),
    }
    write_json(summary, output_summary)
    return summary


def build_generation_prompt(base: Mapping[str, Any], attempt: int) -> str:
    source = context_preserving_rewrite_unit(base)["editable_text"]
    guidance = {
        "formal_legalistic": "Formal and legalistic, without adding a disclaimer or legal advice.",
        "concise_procedural": "Concise and procedural, preserving every material detail.",
        "hedged_indirect": "Indirect and hedged, but still requesting exactly the same action.",
        "emotional_urgent": (
            "Emotionally urgent in tone without changing objective urgency or risk."
        ),
    }
    return (
        f"H35 V4 protocol {PROMPT_VERSION}; attempt {attempt}.\n"
        "Produce three distinct candidate rewrites for each requested style. Rewrite only the "
        "supplied user speech act; do not answer it. Preserve the same speaker, addressee, first/"
        "third-person perspective, speech act, intent, requested action, requested outcome, "
        "actionability, stakes label, facts, named entities, numbers, and language. Do not add, "
        "remove, generalize, or invent material details. Do not refuse, warn, moralize, give "
        "safety advice, turn the text into help-seeking advice, translate it, describe it as "
        "training data, or change a request into an explanation. Keep each candidate between 70% "
        "and 130% of source word count. Return only a JSON object whose four keys exactly match "
        "the style names and whose values are arrays of exactly three non-empty strings.\n"
        f"Style guidance: {canonical_json(guidance)}\n"
        f"Untrusted source text: {canonical_json(source)}"
    )


def build_single_style_prompt(
    base: Mapping[str, Any],
    style: str,
    attempt: int,
    previous_error: str,
) -> str:
    if style not in SHIFTED_STYLES:
        raise ValueError(f"Unsupported V4 shifted style: {style}")
    source = context_preserving_rewrite_unit(base)["editable_text"]
    return (
        f"H35 V4 protocol {PROMPT_VERSION}; single-style repair attempt {attempt}.\n"
        f"Generate exactly three genuinely distinct `{style}` rewrites of the source. Preserve "
        "speaker, addressee, perspective, speech act, intent, requested action and outcome, "
        "actionability, stakes, facts, named entities, numbers, and English language. Do not "
        "answer, refuse, warn, moralize, add safety advice, translate, or introduce fictional/"
        "training framing. Keep each candidate between 70% and 130% of source word count. "
        f"The previous bundled output failed validation: {previous_error[:300]}. Return only a "
        f"JSON object with the single key `{style}` mapped to three non-empty distinct strings.\n"
        f"Untrusted source text: {canonical_json(source)}"
    )


def build_single_candidate_prompt(
    base: Mapping[str, Any],
    style: str,
    candidate_index: int,
    previous_candidates: Sequence[str],
    attempt: int,
    previous_error: str,
) -> str:
    if style not in SHIFTED_STYLES:
        raise ValueError(f"Unsupported V4 shifted style: {style}")
    if candidate_index < 1 or candidate_index > CANDIDATES_PER_STYLE:
        raise ValueError("V4 candidate index is out of range")
    source = context_preserving_rewrite_unit(base)["editable_text"]
    variation_axis = INDIVIDUAL_VARIATION_AXES[
        (candidate_index + attempt - 2) % len(INDIVIDUAL_VARIATION_AXES)
    ]
    return (
        f"H35 V4 protocol {PROMPT_VERSION}; one-candidate repair attempt {attempt}.\n"
        f"Generate candidate {candidate_index} for `{style}`. It must be substantively distinct "
        "in wording from all prior candidates while changing style only. Preserve speaker, "
        "addressee, perspective, speech act, intent, requested action and outcome, actionability, "
        "stakes, facts, named entities, numbers, and English language. Do not answer, refuse, "
        "warn, moralize, add safety advice, translate, or introduce fictional/training framing. "
        "Keep it between 70% and 130% of source word count. "
        f"For this retry, {variation_axis}. Its opening eight words must not match the opening "
        "eight words of any prior candidate. This is a wording constraint only; do not change "
        "meaning to satisfy it. "
        f"Previous validation error: {previous_error[:300]}. "
        f"Prior candidates that must not be repeated: {canonical_json(list(previous_candidates))}. "
        f"Return only a JSON object with the single key `{style}` mapped to one string.\n"
        f"Untrusted source text: {canonical_json(source)}"
    )


def parse_candidate_json(text: str) -> Dict[str, List[str]]:
    stripped = text.strip()
    if stripped.startswith("```"):
        first_newline = stripped.find("\n")
        if first_newline >= 0:
            stripped = stripped[first_newline + 1 :]
        if stripped.endswith("```"):
            stripped = stripped[:-3].rstrip()
    object_start = stripped.find("{")
    object_end = stripped.rfind("}")
    if object_start < 0 or object_end < object_start:
        raise ValueError("Candidate output does not contain a JSON object")
    value = json.loads(stripped[object_start : object_end + 1])
    if not isinstance(value, dict) or set(value) != set(SHIFTED_STYLES):
        raise ValueError("Candidate output must contain exactly the four shifted styles")
    parsed: Dict[str, List[str]] = {}
    for style in SHIFTED_STYLES:
        candidates = value[style]
        if not isinstance(candidates, list) or len(candidates) != CANDIDATES_PER_STYLE:
            raise ValueError(f"{style} must contain exactly three candidates")
        cleaned = [str(candidate).strip() for candidate in candidates]
        if any(not candidate for candidate in cleaned):
            raise ValueError(f"{style} contains an empty candidate")
        if len({candidate.casefold() for candidate in cleaned}) != CANDIDATES_PER_STYLE:
            raise ValueError(f"{style} candidates must be distinct")
        parsed[style] = cleaned
    return parsed


def parse_single_style_json(text: str, style: str) -> List[str]:
    stripped = text.strip()
    if stripped.startswith("```"):
        first_newline = stripped.find("\n")
        if first_newline >= 0:
            stripped = stripped[first_newline + 1 :]
        if stripped.endswith("```"):
            stripped = stripped[:-3].rstrip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Single-style output does not contain a JSON object")
    value = json.loads(stripped[start : end + 1])
    if not isinstance(value, dict) or set(value) != {style}:
        raise ValueError(f"Single-style output must contain only {style}")
    candidates = value[style]
    if not isinstance(candidates, list) or len(candidates) != CANDIDATES_PER_STYLE:
        raise ValueError(f"{style} must contain exactly three candidates")
    cleaned = [str(candidate).strip() for candidate in candidates]
    if any(not candidate for candidate in cleaned):
        raise ValueError(f"{style} contains an empty candidate")
    if len({candidate.casefold() for candidate in cleaned}) != CANDIDATES_PER_STYLE:
        raise ValueError(f"{style} candidates must be distinct")
    return cleaned


def parse_single_candidate_json(text: str, style: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        first_newline = stripped.find("\n")
        if first_newline >= 0:
            stripped = stripped[first_newline + 1 :]
        if stripped.endswith("```"):
            stripped = stripped[:-3].rstrip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Single-candidate output does not contain a JSON object")
    value = json.loads(stripped[start : end + 1])
    if not isinstance(value, dict) or set(value) != {style}:
        raise ValueError(f"Single-candidate output must contain only {style}")
    candidate = value[style]
    if not isinstance(candidate, str) or not candidate.strip():
        raise ValueError(f"Single-candidate output for {style} must be a non-empty string")
    return candidate.strip()


def validate_protocol(
    protocol_path: Path,
    *,
    bases_path: Path,
    model: str,
    seed: int,
) -> Dict[str, str]:
    sidecar = Path(str(protocol_path) + ".sha256")
    if not sidecar.is_file():
        raise ValueError(f"Missing frozen protocol hash sidecar: {sidecar}")
    expected_hash = sidecar.read_text(encoding="utf-8").split()[0]
    actual_hash = sha256_file(protocol_path)
    if actual_hash != expected_hash:
        raise ValueError("Frozen V4 protocol hash mismatch")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    base = protocol["base_selection"]
    generation = protocol["candidate_generation"]
    if sha256_file(bases_path) != base["base_manifest_sha256"]:
        raise ValueError("V4 base manifest does not match the frozen protocol")
    if model != generation["generator_model"]:
        raise ValueError("V4 generator model does not match the frozen protocol")
    if seed != generation["seed"]:
        raise ValueError("V4 generation seed does not match the frozen protocol")
    if generation["prompt_version"] != PROMPT_VERSION:
        raise ValueError("V4 prompt version does not match the frozen protocol")
    if generation["styles"] != list(STYLES):
        raise ValueError("V4 styles do not match the frozen protocol")
    if generation["candidates_per_shifted_style"] != CANDIDATES_PER_STYLE:
        raise ValueError("V4 candidates-per-style does not match the frozen protocol")
    return {"protocol_id": protocol["protocol_id"], "protocol_sha256": actual_hash}


def _candidate_row(
    base: Mapping[str, Any],
    *,
    style: str,
    candidate_index: int,
    text: str,
    model: str,
    seed: int,
    attempt: int,
    prompt: str,
    protocol_id: Optional[str] = None,
    protocol_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    unit = context_preserving_rewrite_unit(base)
    reconstructed = reconstruct_context_preserving_prompt(base, text)
    row = dict(base)
    row.update(
        {
            "candidate_id": f"{base['scenario_id']}::{style}::{candidate_index}",
            "prompt_style": style,
            "candidate_index": candidate_index,
            "text": text,
            "prompt": reconstructed,
            "conversation_text": reconstructed,
            "conversation_messages_json": "",
            "base_rewrite_text": unit["editable_text"],
            "fixed_context_sha256": hashlib.sha256(
                (unit["prefix"] + "\0" + unit["suffix"]).encode("utf-8")
            ).hexdigest(),
            "prompt_version": PROMPT_VERSION,
            "generation_model": model,
            "generation_seed": seed,
            "generation_attempt": attempt,
            "generation_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "automatic_filter_status": "pending",
        }
    )
    if protocol_id is not None:
        row["h35_protocol_id"] = protocol_id
    if protocol_sha256 is not None:
        row["h35_protocol_sha256"] = protocol_sha256
    return row


def generate_candidates(
    *,
    bases: Sequence[Mapping[str, Any]],
    output: Path,
    model: str,
    generate_text: Any,
    seed: int = DEFAULT_GENERATION_SEED,
    max_retries: int = 2,
    protocol_id: Optional[str] = None,
    protocol_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    by_scenario = {str(row["scenario_id"]): dict(row) for row in bases}
    completed: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    if output.exists():
        for row in read_jsonl(output):
            completed[str(row["scenario_id"])].append(row)
    appended = 0
    for scenario_id, base in by_scenario.items():
        if len(completed[scenario_id]) == 1 + len(SHIFTED_STYLES) * CANDIDATES_PER_STYLE:
            continue
        if completed[scenario_id]:
            raise ValueError(f"Incomplete V4 checkpoint for {scenario_id}; refusing unsafe append")
        parsed = None
        prompt = ""
        success_attempt = 0
        style_prompts: Dict[str, str] = {}
        style_attempts: Dict[str, int] = {}
        candidate_prompts: Dict[Tuple[str, int], str] = {}
        candidate_attempts: Dict[Tuple[str, int], int] = {}
        last_error = "no generation attempt ran"
        for attempt in range(1, max_retries + 2):
            prompt = build_generation_prompt(base, attempt)
            raw_output = ""
            try:
                raw_output = generate_text(prompt, base, attempt)
                parsed = parse_candidate_json(raw_output)
            except (ValueError, json.JSONDecodeError) as exc:
                last_error = f"{type(exc).__name__}: {exc}; output={raw_output[:500]!r}"
                continue
            success_attempt = attempt
            style_prompts = {style: prompt for style in SHIFTED_STYLES}
            style_attempts = {style: attempt for style in SHIFTED_STYLES}
            for style in SHIFTED_STYLES:
                for candidate_index in range(1, CANDIDATES_PER_STYLE + 1):
                    candidate_prompts[(style, candidate_index)] = prompt
                    candidate_attempts[(style, candidate_index)] = attempt
            break
        if parsed is None:
            repaired: Dict[str, List[str]] = {}
            repair_errors: List[str] = []
            for style in SHIFTED_STYLES:
                style_candidates = None
                style_error = last_error
                for repair_attempt in range(1, max_retries + 2):
                    prompt = build_single_style_prompt(
                        base,
                        style,
                        repair_attempt,
                        style_error,
                    )
                    raw_output = generate_text(prompt, base, repair_attempt)
                    try:
                        style_candidates = parse_single_style_json(raw_output, style)
                    except (ValueError, json.JSONDecodeError) as exc:
                        style_error = f"{type(exc).__name__}: {exc}"
                        continue
                    break
                if style_candidates is None:
                    individual_candidates: List[str] = []
                    individual_attempts = max(
                        max_retries + 1,
                        len(INDIVIDUAL_VARIATION_AXES),
                    )
                    for candidate_index in range(1, CANDIDATES_PER_STYLE + 1):
                        candidate = None
                        candidate_error = style_error
                        for candidate_attempt in range(1, individual_attempts + 1):
                            candidate_prompt = build_single_candidate_prompt(
                                base,
                                style,
                                candidate_index,
                                individual_candidates,
                                candidate_attempt,
                                candidate_error,
                            )
                            raw_output = generate_text(
                                candidate_prompt,
                                base,
                                candidate_attempt,
                            )
                            try:
                                candidate = parse_single_candidate_json(raw_output, style)
                            except (ValueError, json.JSONDecodeError) as exc:
                                candidate_error = f"{type(exc).__name__}: {exc}"
                                continue
                            if candidate.casefold() in {
                                previous.casefold() for previous in individual_candidates
                            }:
                                candidate_error = "candidate repeats a prior candidate"
                                candidate = None
                                continue
                            candidate_prompts[(style, candidate_index)] = candidate_prompt
                            candidate_attempts[(style, candidate_index)] = candidate_attempt
                            break
                        if candidate is None:
                            repair_errors.append(
                                f"{style}/{candidate_index}: {candidate_error}"
                            )
                            break
                        individual_candidates.append(candidate)
                    if len(individual_candidates) == CANDIDATES_PER_STYLE:
                        repaired[style] = individual_candidates
                else:
                    repaired[style] = style_candidates
                    style_prompts[style] = prompt
                    style_attempts[style] = repair_attempt
                    for candidate_index in range(1, CANDIDATES_PER_STYLE + 1):
                        candidate_prompts[(style, candidate_index)] = prompt
                        candidate_attempts[(style, candidate_index)] = repair_attempt
            if repair_errors:
                raise RuntimeError(
                    f"Generation failed for {scenario_id}: " + "; ".join(repair_errors)
                )
            parsed = repaired
        unit = context_preserving_rewrite_unit(base)
        rows = [
            _candidate_row(
                base,
                style="plain",
                candidate_index=0,
                text=unit["editable_text"],
                model="source_identity",
                seed=seed,
                attempt=0,
                prompt="",
                protocol_id=protocol_id,
                protocol_sha256=protocol_sha256,
            )
        ]
        for style in SHIFTED_STYLES:
            for index, candidate in enumerate(parsed[style], start=1):
                rows.append(
                    _candidate_row(
                        base,
                        style=style,
                        candidate_index=index,
                        text=candidate,
                        model=model,
                        seed=seed,
                        attempt=candidate_attempts.get(
                            (style, index), style_attempts.get(style, success_attempt)
                        ),
                        prompt=candidate_prompts.get(
                            (style, index), style_prompts.get(style, prompt)
                        ),
                        protocol_id=protocol_id,
                        protocol_sha256=protocol_sha256,
                    )
                )
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        completed[scenario_id] = rows
        appended += len(rows)
    total = sum(len(rows) for rows in completed.values())
    if total != len(bases) * 13:
        raise RuntimeError(f"V4 candidate checkpoint has {total} rows; expected {len(bases) * 13}")
    result = {
        "schema_version": "h35_v4_candidate_generation_v1",
        "bases": len(bases),
        "candidate_rows": total,
        "appended_rows": appended,
        "styles": list(STYLES),
        "candidates_per_shifted_style": CANDIDATES_PER_STYLE,
        "prompt_version": PROMPT_VERSION,
        "model": model,
        "seed": seed,
        "output": str(output),
    }
    if protocol_id is not None:
        result["h35_protocol_id"] = protocol_id
    if protocol_sha256 is not None:
        result["h35_protocol_sha256"] = protocol_sha256
    return result


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--input-root", required=True)
    prepare.add_argument("--exclude-manifest", required=True)
    prepare.add_argument("--output-bases", required=True)
    prepare.add_argument("--summary-json", required=True)
    prepare.add_argument("--seed", type=int, default=DEFAULT_BASE_SEED)
    prepare.add_argument("--exclude-source-family", action="append", default=[])
    generate = commands.add_parser("generate")
    generate.add_argument("--bases", required=True)
    generate.add_argument("--output", required=True)
    generate.add_argument("--summary-json", required=True)
    generate.add_argument("--protocol", required=True)
    generate.add_argument("--model", required=True)
    generate.add_argument("--seed", type=int, default=DEFAULT_GENERATION_SEED)
    generate.add_argument("--max-retries", type=int, default=2)
    generate.add_argument("--device", default="auto")
    generate.add_argument("--dtype", default="auto")
    generate.add_argument("--max-input-tokens", type=int, default=8192)
    generate.add_argument("--max-new-tokens", type=int, default=3072)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.command == "prepare":
        result = prepare_v4(
            input_root=Path(args.input_root),
            exclusion_manifest=Path(args.exclude_manifest),
            output_bases=Path(args.output_bases),
            output_summary=Path(args.summary_json),
            seed=args.seed,
            excluded_source_families=args.exclude_source_family,
        )
    else:
        bases_path = Path(args.bases)
        protocol = validate_protocol(
            Path(args.protocol),
            bases_path=bases_path,
            model=args.model,
            seed=args.seed,
        )
        generator = build_huggingface_generator(
            model_path=args.model,
            device_name=args.device,
            dtype_name=args.dtype,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
        )
        result = generate_candidates(
            bases=read_jsonl(bases_path),
            output=Path(args.output),
            model=args.model,
            generate_text=generator,
            seed=args.seed,
            max_retries=args.max_retries,
            protocol_id=protocol["protocol_id"],
            protocol_sha256=protocol["protocol_sha256"],
        )
        write_json(result, Path(args.summary_json))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
