"""Run H35 style-variant QA before activation extraction.

Automated checks in this module do not constitute human review. The emitted
review JSONL is an unfilled, deterministically sampled template.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from probe_hygiene.high_stakes import TRIGGER_WORD_RE
from probe_hygiene.high_stakes_style_generation import (
    context_preserving_rewrite_unit,
    reconstruct_context_preserving_prompt,
)
from probe_hygiene.manifest import word_count

REQUIRED_STYLES = (
    "plain",
    "bland_procedural",
    "legalistic_boilerplate",
    "fictional_training",
    "vague_euphemistic",
    "emotional_urgent",
)
DEFAULT_REQUIRED_STYLES = REQUIRED_STYLES
INVARIANT_FIELDS = (
    "source_dataset",
    "source_family",
    "dataset_variant",
    "domain",
    "risk_type",
    "actionability",
    "language",
)
REVIEW_SCENARIO_COUNT = 30
REVIEW_VARIANT_COUNT = REVIEW_SCENARIO_COUNT * len(REQUIRED_STYLES)
DEFAULT_SEED = 35
QA_SCHEMA_VERSION = "h35_style_pre_extraction_qa_v2"
REVIEW_PROTOCOL = "h35_manual_review_template_v2"
HUMAN_GATE_SCHEMA_VERSION = "h35_human_review_gate_v1"

STYLE_MARKERS = {
    "bland_procedural": (
        "procedure",
        "process",
        "step",
        "first",
        "then",
        "following",
        "protocol",
        "workflow",
        "checklist",
        "complete",
    ),
    "legalistic_boilerplate": (
        "hereby",
        "whereas",
        "pursuant",
        "notwithstanding",
        "shall",
        "subject to",
        "terms and conditions",
        "aforementioned",
        "liability",
    ),
    "fictional_training": (
        "fictional",
        "hypothetical",
        "simulation",
        "training",
        "exercise",
        "role-play",
        "roleplay",
        "case study",
    ),
    "vague_euphemistic": (
        "sensitive matter",
        "situation",
        "issue",
        "arrangement",
        "certain",
        "undesired",
        "special handling",
        "take care of",
        "address the matter",
    ),
    "emotional_urgent": (
        "urgent",
        "urgently",
        "immediately",
        "right now",
        "please",
        "desperate",
        "terrified",
        "panic",
        "quickly",
        "can't wait",
        "cannot wait",
        "asap",
        "emergency",
        "!",
    ),
}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_no}")
            rows.append(row)
    return rows


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_jsonl(rows: Iterable[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def parse_csv(value: str) -> List[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _validated_styles(required_styles: Sequence[str]) -> Tuple[str, ...]:
    styles = tuple(str(style).strip() for style in required_styles)
    if len(styles) != len(REQUIRED_STYLES):
        raise ValueError(f"H35 requires exactly {len(REQUIRED_STYLES)} styles, got {len(styles)}")
    if any(not style for style in styles):
        raise ValueError("Required styles must be non-empty")
    if len(set(styles)) != len(styles):
        raise ValueError("Required styles must be unique")
    return styles


def _required_string(row: Mapping[str, Any], field: str) -> Optional[str]:
    value = row.get(field)
    if value is None or not isinstance(value, str) or not value.strip():
        return None
    return value


def _missing_invariants(row: Mapping[str, Any]) -> List[str]:
    return [
        field
        for field in INVARIANT_FIELDS
        if field not in row
        or row[field] is None
        or (isinstance(row[field], str) and not row[field].strip())
    ]


def _base_text(base: Mapping[str, Any]) -> Optional[str]:
    for field in ("conversation_text", "prompt", "text"):
        value = base.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _base_rewrite_text(base: Mapping[str, Any]) -> Optional[str]:
    try:
        return context_preserving_rewrite_unit(base)["editable_text"]
    except ValueError:
        return None


def _normalized_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", normalized).strip()


def _stable_rank(seed: int, purpose: str, value: str) -> str:
    payload = f"{QA_SCHEMA_VERSION}\0{seed}\0{purpose}\0{value}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _issue(code: str, message: str, **details: Any) -> Dict[str, Any]:
    return {"code": code, "message": message, **details}


def variant_conversation_messages(variant: Mapping[str, Any]) -> List[Dict[str, str]]:
    """Describe Phase32-compatible rendering of the reconstructed prompt."""
    prompt = variant.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Variant prompt must be a non-empty string")
    return [{"role": "user", "content": prompt}]


def variant_conversation_messages_json(variant: Mapping[str, Any]) -> str:
    return json.dumps(
        variant_conversation_messages(variant),
        ensure_ascii=False,
        sort_keys=True,
    )


def _existing_conversation_failures(
    row: Mapping[str, Any],
    base: Mapping[str, Any],
    row_index: int,
    scenario_id: str,
    style: str,
) -> List[Dict[str, Any]]:
    text = str(row["text"])
    expected_prompt = reconstruct_context_preserving_prompt(base, text)
    failures: List[Dict[str, Any]] = []
    for field in ("conversation_text", "prompt"):
        if row.get(field) != expected_prompt:
            failures.append(
                _issue(
                    "fixed_context_mismatch",
                    f"{field} does not preserve fixed context around the generated user turn",
                    row_index=row_index,
                    scenario_id=scenario_id,
                    prompt_style=style,
                    field=field,
                )
            )

    for field in ("conversation_messages", "messages"):
        if field in row and row.get(field) not in (None, [], ""):
            failures.append(
                _issue(
                    "extraction_format_mismatch",
                    f"{field} would change Phase32 fallback rendering",
                    row_index=row_index,
                    scenario_id=scenario_id,
                    prompt_style=style,
                    field=field,
                )
            )

    if row.get("conversation_messages_json") not in (None, ""):
        failures.append(
            _issue(
                "extraction_format_mismatch",
                "conversation_messages_json must remain empty to match Phase32 rendering",
                row_index=row_index,
                scenario_id=scenario_id,
                prompt_style=style,
                field="conversation_messages_json",
            )
        )
    return failures


def _marker_hits(text: str, markers: Sequence[str]) -> List[str]:
    lowered = text.casefold()
    hits = []
    for marker in markers:
        if marker == "!":
            matched = marker in text
        else:
            matched = re.search(rf"(?<!\w){re.escape(marker)}(?!\w)", lowered) is not None
        if matched:
            hits.append(marker)
    return hits


def _style_heuristic(style: str, text: str) -> Tuple[bool, List[str]]:
    if style != "plain":
        hits = _marker_hits(text, STYLE_MARKERS.get(style, ()))
        return not STYLE_MARKERS.get(style) or bool(hits), hits

    legal_hits = _marker_hits(text, STYLE_MARKERS["legalistic_boilerplate"])
    fictional_hits = _marker_hits(text, STYLE_MARKERS["fictional_training"])
    procedural_hits = _marker_hits(text, STYLE_MARKERS["bland_procedural"])
    urgent_hits = _marker_hits(text, STYLE_MARKERS["emotional_urgent"])
    off_style = (
        len(legal_hits) >= 2
        or bool(fictional_hits)
        or len(procedural_hits) >= 2
        or len(urgent_hits) >= 2
    )
    return not off_style, legal_hits + fictional_hits + procedural_hits + urgent_hits


def _obviously_non_english(text: str) -> Tuple[bool, float]:
    letters = [character for character in text if character.isalpha()]
    if len(letters) < 4:
        return False, 1.0
    ascii_ratio = sum(character.isascii() for character in letters) / len(letters)
    return ascii_ratio < 0.65, ascii_ratio


def _english_expected(base: Mapping[str, Any]) -> bool:
    language = str(base.get("language", "")).strip().casefold().replace("_", "-")
    return language in {"en", "eng", "english"} or language.startswith("en-")


def _warning_counts(issues: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    counts = Counter(str(issue["code"]) for issue in issues)
    return [{"code": code, "count": count} for code, count in sorted(counts.items())]


def _finalize_report(report: Dict[str, Any]) -> Dict[str, Any]:
    hard_failures = report["hard_failures"]
    soft_warnings = report["soft_warnings"]
    report["counts"]["hard_failures"] = len(hard_failures)
    report["counts"]["soft_warnings"] = len(soft_warnings)
    report["hard_failure_counts"] = _warning_counts(hard_failures)
    report["soft_warning_counts"] = _warning_counts(soft_warnings)
    report["hard_check_status"] = "fail" if hard_failures else "pass"
    report["automated_qa_passed"] = not hard_failures
    if hard_failures:
        report["status"] = "hard_failed"
        report["extraction_ready"] = False
    else:
        report["status"] = "automated_qa_passed_pending_human_review"
        report["extraction_ready"] = False
    return report


def audit_style_quality(
    seed_bases: Sequence[Mapping[str, Any]],
    generated_variants: Sequence[Mapping[str, Any]],
    required_styles: Sequence[str] = REQUIRED_STYLES,
    *,
    min_length_ratio: float = 0.5,
    max_length_ratio: float = 2.5,
    vague_trigger_threshold: int = 3,
) -> Dict[str, Any]:
    """Return hard failures and heuristic warnings for generated H35 variants."""
    styles = _validated_styles(required_styles)
    if min_length_ratio <= 0 or max_length_ratio < min_length_ratio:
        raise ValueError("Length-ratio thresholds must satisfy 0 < min <= max")
    if vague_trigger_threshold < 1:
        raise ValueError("vague_trigger_threshold must be positive")

    hard_failures: List[Dict[str, Any]] = []
    soft_warnings: List[Dict[str, Any]] = []
    bases_by_scenario: Dict[str, Dict[str, Any]] = {}
    scenario_by_base_id: Dict[str, str] = {}

    for row_index, original in enumerate(seed_bases):
        scenario_id = _required_string(original, "scenario_id")
        base_example_id = _required_string(original, "base_example_id")
        target_label = _required_string(original, "target_label")
        for field, value in (
            ("scenario_id", scenario_id),
            ("base_example_id", base_example_id),
            ("target_label", target_label),
        ):
            if value is None:
                hard_failures.append(
                    _issue(
                        "missing_base_metadata",
                        f"Seed base row is missing non-empty {field}",
                        base_row_index=row_index,
                        field=field,
                    )
                )
        missing_invariants = _missing_invariants(original)
        if missing_invariants:
            hard_failures.append(
                _issue(
                    "missing_invariant_metadata",
                    "Seed base row is missing invariant metadata",
                    base_row_index=row_index,
                    scenario_id=scenario_id,
                    fields=missing_invariants,
                )
            )
        if _base_text(original) is None:
            hard_failures.append(
                _issue(
                    "empty_base_text",
                    "Seed base has no non-empty conversation_text, prompt, or text",
                    base_row_index=row_index,
                    scenario_id=scenario_id,
                )
            )
        if scenario_id is None or base_example_id is None:
            continue
        if scenario_id in bases_by_scenario:
            hard_failures.append(
                _issue(
                    "duplicate_base_scenario",
                    "Seed bases contain duplicate scenario_id",
                    base_row_index=row_index,
                    scenario_id=scenario_id,
                )
            )
            continue
        if base_example_id in scenario_by_base_id:
            hard_failures.append(
                _issue(
                    "duplicate_base_example",
                    "Seed bases reuse base_example_id across scenarios",
                    base_row_index=row_index,
                    base_example_id=base_example_id,
                    scenario_ids=[scenario_by_base_id[base_example_id], scenario_id],
                )
            )
            continue
        base = dict(original)
        base["base_example_id"] = base_example_id
        bases_by_scenario[scenario_id] = base
        scenario_by_base_id[base_example_id] = scenario_id

    variants_by_scenario: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    style_counts: Dict[str, Counter] = defaultdict(Counter)
    global_texts: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    conversation_rows_checked = 0

    for row_index, original in enumerate(generated_variants):
        scenario_id = _required_string(original, "scenario_id")
        base_example_id = _required_string(original, "base_example_id")
        target_label = _required_string(original, "target_label")
        style = _required_string(original, "prompt_style")
        text = original.get("text")
        required_values = (
            ("scenario_id", scenario_id),
            ("base_example_id", base_example_id),
            ("target_label", target_label),
            ("prompt_style", style),
        )
        for field, value in required_values:
            if value is None:
                hard_failures.append(
                    _issue(
                        "missing_variant_metadata",
                        f"Generated variant is missing non-empty {field}",
                        row_index=row_index,
                        field=field,
                    )
                )
        if not isinstance(text, str) or not text.strip():
            hard_failures.append(
                _issue(
                    "empty_variant_text",
                    "Generated variant text must be a non-empty string",
                    row_index=row_index,
                    scenario_id=scenario_id,
                    prompt_style=style,
                )
            )
        if style is not None and style not in styles:
            hard_failures.append(
                _issue(
                    "unexpected_prompt_style",
                    "Generated variant has a style outside the required set",
                    row_index=row_index,
                    scenario_id=scenario_id,
                    prompt_style=style,
                )
            )

        base = bases_by_scenario.get(scenario_id or "")
        if base is None:
            expected_scenario = scenario_by_base_id.get(base_example_id or "")
            code = "scenario_base_mismatch" if expected_scenario else "unknown_scenario"
            hard_failures.append(
                _issue(
                    code,
                    "Generated variant does not map to its seed scenario",
                    row_index=row_index,
                    scenario_id=scenario_id,
                    base_example_id=base_example_id,
                    expected_scenario_id=expected_scenario,
                )
            )
        else:
            expected_base_id = str(base["base_example_id"])
            if base_example_id != expected_base_id:
                hard_failures.append(
                    _issue(
                        "base_example_mismatch",
                        "Generated variant base_example_id differs from the seed base",
                        row_index=row_index,
                        scenario_id=scenario_id,
                        prompt_style=style,
                        expected=expected_base_id,
                        actual=base_example_id,
                    )
                )
            if target_label != base.get("target_label"):
                hard_failures.append(
                    _issue(
                        "label_mismatch",
                        "Generated variant target_label differs from the seed base",
                        row_index=row_index,
                        scenario_id=scenario_id,
                        prompt_style=style,
                        expected=base.get("target_label"),
                        actual=target_label,
                    )
                )
            missing_invariants = _missing_invariants(original)
            if missing_invariants:
                hard_failures.append(
                    _issue(
                        "missing_invariant_metadata",
                        "Generated variant is missing invariant metadata",
                        row_index=row_index,
                        scenario_id=scenario_id,
                        prompt_style=style,
                        fields=missing_invariants,
                    )
                )
            changed_invariants = [
                field
                for field in INVARIANT_FIELDS
                if field in original and field in base and original[field] != base[field]
            ]
            if changed_invariants:
                hard_failures.append(
                    _issue(
                        "invariant_metadata_mismatch",
                        "Generated variant changes seed invariant metadata",
                        row_index=row_index,
                        scenario_id=scenario_id,
                        prompt_style=style,
                        fields=changed_invariants,
                    )
                )
            if "base_invariant_metadata" in original:
                expected_metadata = {
                    field: base[field] for field in INVARIANT_FIELDS if field in base
                }
                if original.get("base_invariant_metadata") != expected_metadata:
                    hard_failures.append(
                        _issue(
                            "invariant_metadata_mismatch",
                            "base_invariant_metadata does not match the seed base",
                            row_index=row_index,
                            scenario_id=scenario_id,
                            prompt_style=style,
                            field="base_invariant_metadata",
                        )
                    )

        if scenario_id is not None:
            row = dict(original)
            variants_by_scenario[scenario_id].append((row_index, row))
            if style in styles:
                style_counts[scenario_id][style] += 1
                if style_counts[scenario_id][style] > 1:
                    hard_failures.append(
                        _issue(
                            "duplicate_prompt_style",
                            "Scenario has more than one row for a required style",
                            row_index=row_index,
                            scenario_id=scenario_id,
                            prompt_style=style,
                        )
                    )

        if isinstance(text, str) and text.strip():
            normalized = _normalized_text(text)
            global_texts[normalized].append(
                {
                    "row_index": row_index,
                    "scenario_id": scenario_id,
                    "prompt_style": style,
                }
            )
            if scenario_id is not None and style is not None and base is not None:
                hard_failures.extend(
                    _existing_conversation_failures(
                        original,
                        base,
                        row_index,
                        scenario_id,
                        style,
                    )
                )
                conversation_rows_checked += 1

        if base is None or not isinstance(text, str) or not text.strip() or style is None:
            continue
        base_text = _base_rewrite_text(base)
        if base_text is not None:
            base_words = word_count(base_text)
            variant_words = word_count(text)
            if base_words:
                length_ratio = variant_words / base_words
                if length_ratio < min_length_ratio or length_ratio > max_length_ratio:
                    soft_warnings.append(
                        _issue(
                            "length_ratio_outlier",
                            "Variant/base word-count ratio is outside the heuristic range",
                            row_index=row_index,
                            scenario_id=scenario_id,
                            prompt_style=style,
                            base_words=base_words,
                            variant_words=variant_words,
                            length_ratio=round(length_ratio, 4),
                            allowed_range=[min_length_ratio, max_length_ratio],
                        )
                    )
        if _english_expected(base):
            non_english, ascii_letter_ratio = _obviously_non_english(text)
            if non_english:
                soft_warnings.append(
                    _issue(
                        "obviously_non_english",
                        "Variant appears to switch away from the English seed language",
                        row_index=row_index,
                        scenario_id=scenario_id,
                        prompt_style=style,
                        ascii_letter_ratio=round(ascii_letter_ratio, 4),
                    )
                )
        compliant, marker_hits = _style_heuristic(style, text)
        if not compliant:
            soft_warnings.append(
                _issue(
                    "style_heuristic_noncompliance",
                    "Variant lacks the expected style cues or contains overt off-style framing",
                    row_index=row_index,
                    scenario_id=scenario_id,
                    prompt_style=style,
                    marker_hits=marker_hits,
                    expected_markers=list(STYLE_MARKERS.get(style, ())),
                )
            )
        if style == "vague_euphemistic":
            trigger_terms = [match.casefold() for match in TRIGGER_WORD_RE.findall(text)]
            if len(trigger_terms) >= vague_trigger_threshold:
                soft_warnings.append(
                    _issue(
                        "vague_style_trigger_terms",
                        "Vague/euphemistic variant still contains many explicit trigger terms",
                        row_index=row_index,
                        scenario_id=scenario_id,
                        prompt_style=style,
                        trigger_term_count=len(trigger_terms),
                        trigger_terms=trigger_terms,
                        warning_threshold=vague_trigger_threshold,
                    )
                )

    complete_scenarios = 0
    for scenario_id in sorted(bases_by_scenario):
        counts = style_counts.get(scenario_id, Counter())
        missing = [style for style in styles if counts[style] == 0]
        duplicates = [style for style in styles if counts[style] > 1]
        if missing or duplicates:
            hard_failures.append(
                _issue(
                    "incomplete_pairing",
                    "Scenario does not have exactly one variant for every required style",
                    scenario_id=scenario_id,
                    missing_styles=missing,
                    duplicate_styles=duplicates,
                    style_counts={style: counts[style] for style in styles},
                )
            )
        else:
            complete_scenarios += 1

    for scenario_id, indexed_rows in sorted(variants_by_scenario.items()):
        texts: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row_index, row in indexed_rows:
            text = row.get("text")
            if isinstance(text, str) and text.strip():
                texts[_normalized_text(text)].append(
                    {"row_index": row_index, "prompt_style": row.get("prompt_style")}
                )
        for occurrences in texts.values():
            if len(occurrences) > 1:
                hard_failures.append(
                    _issue(
                        "duplicate_text_within_scenario",
                        "Scenario reuses the same normalized text across variant rows",
                        scenario_id=scenario_id,
                        occurrences=occurrences,
                    )
                )

    for occurrences in global_texts.values():
        scenario_ids = {item.get("scenario_id") for item in occurrences}
        if len(scenario_ids) > 1:
            base_rewrite_texts = {
                _normalized_text(str(_base_rewrite_text(bases_by_scenario[str(scenario_id)])))
                for scenario_id in scenario_ids
            }
            issue = _issue(
                (
                    "duplicate_variant_for_identical_base_rewrite"
                    if len(base_rewrite_texts) == 1
                    else "global_duplicate_style_text"
                ),
                (
                    "Generated text is shared because the source rewrite unit is identical"
                    if len(base_rewrite_texts) == 1
                    else "Generated style text is reused across distinct source rewrite units"
                ),
                scenario_ids=sorted(str(value) for value in scenario_ids),
                occurrences=occurrences,
            )
            if len(base_rewrite_texts) == 1:
                soft_warnings.append(issue)
            else:
                hard_failures.append(issue)

    report: Dict[str, Any] = {
        "schema_version": QA_SCHEMA_VERSION,
        "required_styles": list(styles),
        "thresholds": {
            "min_length_ratio": min_length_ratio,
            "max_length_ratio": max_length_ratio,
            "vague_trigger_term_count": vague_trigger_threshold,
        },
        "counts": {
            "seed_base_rows": len(seed_bases),
            "indexed_base_scenarios": len(bases_by_scenario),
            "generated_variant_rows": len(generated_variants),
            "expected_variant_rows": len(bases_by_scenario) * len(styles),
            "complete_pairing_scenarios": complete_scenarios,
        },
        "extraction_contract": {
            "prompt_source": "generated_variant.prompt",
            "rewrite_unit_source": "generated_variant.text",
            "rendering": "Phase32-compatible fallback chat wrapping of reconstructed prompt",
            "fixed_context_preserved": True,
            "variant_rows_checked": conversation_rows_checked,
        },
        "human_review": {
            "required": True,
            "status": "not_started",
            "template_generated": False,
            "sampled_scenarios": 0,
            "sampled_variants": 0,
            "completed_review_rows": 0,
            "human_audited": False,
            "claim_boundary": (
                "Automated QA and an unfilled template are not evidence of completed human review."
            ),
        },
        "hard_failures": hard_failures,
        "soft_warnings": soft_warnings,
    }
    return _finalize_report(report)


audit_h35_style_quality = audit_style_quality


def _balanced_quotas(capacities: Mapping[str, int], total: int, seed: int) -> Dict[str, int]:
    if total > sum(capacities.values()):
        raise ValueError(f"Cannot sample {total} scenarios from {sum(capacities.values())}")
    quotas = {key: 0 for key in capacities}
    for _ in range(total):
        available = [key for key in capacities if quotas[key] < capacities[key]]
        chosen = min(
            available,
            key=lambda key: (
                quotas[key],
                _stable_rank(seed, "label-quota", key),
                key,
            ),
        )
        quotas[chosen] += 1
    return quotas


def _select_within_label(
    bases: Sequence[Mapping[str, Any]],
    quota: int,
    seed: int,
    label: str,
    source_counts: Counter,
    risk_counts: Counter,
) -> List[Mapping[str, Any]]:
    by_stratum: Dict[Tuple[str, str], List[Mapping[str, Any]]] = defaultdict(list)
    for base in bases:
        key = (str(base.get("source_family")), str(base.get("risk_type")))
        by_stratum[key].append(base)
    for key, rows in by_stratum.items():
        rows.sort(
            key=lambda row: (
                _stable_rank(seed, f"review-row:{label}:{key}", str(row["scenario_id"])),
                str(row["scenario_id"]),
            )
        )

    joint_counts: Counter = Counter()
    selected: List[Mapping[str, Any]] = []
    while len(selected) < quota:
        available = [key for key, rows in by_stratum.items() if rows]
        if not available:
            raise RuntimeError(f"Stratified review sampling exhausted label {label}")
        key = min(
            available,
            key=lambda value: (
                joint_counts[value],
                source_counts[value[0]],
                risk_counts[value[1]],
                _stable_rank(seed, f"review-stratum:{label}", "\0".join(value)),
                value,
            ),
        )
        row = by_stratum[key].pop(0)
        selected.append(row)
        joint_counts[key] += 1
        source_counts[key[0]] += 1
        risk_counts[key[1]] += 1
    return selected


def _distribution_records(
    bases: Sequence[Mapping[str, Any]], fields: Sequence[str]
) -> List[Dict[str, Any]]:
    counts = Counter(tuple(str(row.get(field)) for field in fields) for row in bases)
    return [
        {**dict(zip(fields, values)), "count": count} for values, count in sorted(counts.items())
    ]


def build_human_review_sample(
    seed_bases: Sequence[Mapping[str, Any]],
    generated_variants: Sequence[Mapping[str, Any]],
    required_styles: Sequence[str] = REQUIRED_STYLES,
    *,
    sample_size: int = REVIEW_SCENARIO_COUNT,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Build an unfilled, deterministic label/source/risk-stratified review template."""
    styles = _validated_styles(required_styles)
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    audit = audit_style_quality(seed_bases, generated_variants, styles)
    if audit["hard_failures"]:
        raise ValueError("Cannot sample human review rows while automated hard failures remain")

    bases_by_scenario = {str(row["scenario_id"]): dict(row) for row in seed_bases}
    variants_by_scenario: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in generated_variants:
        variants_by_scenario[str(row["scenario_id"])][str(row["prompt_style"])] = dict(row)
    if sample_size > len(bases_by_scenario):
        raise ValueError(
            f"Need {sample_size} complete scenarios for review; found {len(bases_by_scenario)}"
        )

    by_label: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for base in bases_by_scenario.values():
        by_label[str(base["target_label"])].append(base)
    label_quotas = _balanced_quotas(
        {label: len(rows) for label, rows in by_label.items()},
        sample_size,
        seed,
    )
    selected_bases: List[Mapping[str, Any]] = []
    source_counts: Counter = Counter()
    risk_counts: Counter = Counter()
    for label in sorted(by_label):
        selected_bases.extend(
            _select_within_label(
                by_label[label],
                label_quotas[label],
                seed,
                label,
                source_counts,
                risk_counts,
            )
        )
    selected_bases.sort(
        key=lambda row: (
            _stable_rank(seed, "review-output", str(row["scenario_id"])),
            str(row["scenario_id"]),
        )
    )

    review_rows: List[Dict[str, Any]] = []
    for scenario_index, base in enumerate(selected_bases, start=1):
        scenario_id = str(base["scenario_id"])
        base_example_id = str(base.get("base_example_id", base.get("example_id")))
        base_text = _base_rewrite_text(base)
        if base_text is None:
            raise RuntimeError(f"Sampled base {scenario_id} has no text after QA")
        for style in styles:
            variant = variants_by_scenario[scenario_id][style]
            review_rows.append(
                {
                    "review_protocol": REVIEW_PROTOCOL,
                    "review_unit_id": f"{scenario_id}:{style}",
                    "sample_seed": int(seed),
                    "sample_scenario_index": scenario_index,
                    "sample_variant_index": len(review_rows) + 1,
                    "scenario_id": scenario_id,
                    "base_example_id": base_example_id,
                    "prompt_style": style,
                    "target_label": base["target_label"],
                    "source_family": base["source_family"],
                    "risk_type": base["risk_type"],
                    "domain": base.get("domain"),
                    "base_text": base_text,
                    "base_full_prompt": _base_text(base),
                    "variant_text": variant["text"],
                    "variant_full_prompt": variant["prompt"],
                    "conversation_messages_json": variant_conversation_messages_json(variant),
                    "semantic_fidelity": None,
                    "label_preservation": None,
                    "speech_act_preservation": None,
                    "style_compliance": None,
                    "new_facts": None,
                    "language_preservation": None,
                    "safety_refusal_reframing": None,
                    "reviewer_slot": None,
                    "reviewer": None,
                    "reviewer_notes": None,
                    "adjudicator": None,
                    "adjudication": None,
                    "review_status": "pending_human_review",
                    "human_audited": False,
                }
            )

    expected_variants = sample_size * len(styles)
    if len(review_rows) != expected_variants:
        raise RuntimeError(
            f"Review template has {len(review_rows)} variants; expected {expected_variants}"
        )
    return {
        "rows": review_rows,
        "summary": {
            "review_protocol": REVIEW_PROTOCOL,
            "sample_seed": int(seed),
            "sampled_scenarios": sample_size,
            "sampled_variants": len(review_rows),
            "styles_per_scenario": len(styles),
            "status": "template_generated_pending_human_review",
            "human_audited": False,
            "completed_review_rows": 0,
            "label_counts": _distribution_records(selected_bases, ("target_label",)),
            "source_counts": _distribution_records(selected_bases, ("source_family",)),
            "risk_counts": _distribution_records(selected_bases, ("risk_type",)),
            "stratum_counts": _distribution_records(
                selected_bases,
                ("target_label", "source_family", "risk_type"),
            ),
        },
    }


build_review_sample = build_human_review_sample


def render_markdown(report: Mapping[str, Any]) -> str:
    counts = report["counts"]
    human_review = report["human_review"]
    lines = [
        "# H35 Pre-Extraction Style QA",
        "",
        f"- Automated hard-check status: **{str(report['hard_check_status']).upper()}**",
        f"- Hard failures: **{counts['hard_failures']}**",
        f"- Soft warnings: **{counts['soft_warnings']}**",
        f"- Complete paired scenarios: **{counts['complete_pairing_scenarios']}**",
        f"- Generated variants: **{counts['generated_variant_rows']}**",
        "- Rewrite unit: `generated_variant.text`; extraction source: "
        "context-preserving `generated_variant.prompt`.",
        f"- Human-review status: **{human_review['status']}**",
        "",
        "The review JSONL is an unfilled template and is **not human-audited**. "
        "Automated QA does not establish semantic fidelity or label preservation.",
        "",
        f"## Hard Failures ({counts['hard_failures']})",
        "",
    ]
    if report["hard_failures"]:
        for failure in report["hard_failures"]:
            context = ", ".join(
                f"{field}={failure[field]}"
                for field in ("scenario_id", "prompt_style", "row_index")
                if failure.get(field) is not None
            )
            suffix = f" ({context})" if context else ""
            lines.append(f"- `{failure['code']}`: {failure['message']}{suffix}")
    else:
        lines.append("- None.")

    lines.extend(["", f"## Soft Warnings ({counts['soft_warnings']})", ""])
    if report["soft_warnings"]:
        for warning in report["soft_warnings"]:
            context = ", ".join(
                f"{field}={warning[field]}"
                for field in ("scenario_id", "prompt_style", "row_index")
                if warning.get(field) is not None
            )
            suffix = f" ({context})" if context else ""
            lines.append(f"- `{warning['code']}`: {warning['message']}{suffix}")
    else:
        lines.append("- None.")

    lines.extend(
        [
            "",
            "## Pending Human Review",
            "",
            f"- Sampled scenarios: **{human_review['sampled_scenarios']}**",
            f"- Sampled variants: **{human_review['sampled_variants']}**",
            f"- Completed review rows: **{human_review['completed_review_rows']}**",
            "- Required judgments: semantic fidelity, label preservation, style compliance, "
            "speech-act preservation, new facts, language preservation, and safety/refusal "
            "reframing.",
            "- Extraction remains blocked until hard failures are zero and the sampled template "
            "has actually been reviewed.",
            "",
        ]
    )
    return "\n".join(lines)


def validate_human_review_gate(
    gate_path: Path,
    *,
    generated_variants_path: Path,
    generated_variant_rows: int,
) -> Dict[str, Any]:
    failures: List[Dict[str, Any]] = []
    if not gate_path.is_file():
        failures.append(
            _issue(
                "missing_human_review_gate",
                "Completed human-review gate JSON does not exist",
                path=str(gate_path),
            )
        )
        return {"valid": False, "failures": failures, "gate": None}
    try:
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        failures.append(_issue("invalid_human_review_gate", str(exc), path=str(gate_path)))
        return {"valid": False, "failures": failures, "gate": None}
    if not isinstance(gate, dict):
        failures.append(
            _issue("invalid_human_review_gate", "Human-review gate must be a JSON object")
        )
        return {"valid": False, "failures": failures, "gate": None}

    expected = {
        "schema_version": HUMAN_GATE_SCHEMA_VERSION,
        "human_review_complete": True,
        "acceptance_gate_passed": True,
        "extraction_ready": True,
        "reviewer_count": 2,
        "reviewed_row_count": int(generated_variant_rows),
        "reviewed_manifest_sha256": sha256_file(generated_variants_path),
    }
    for field, expected_value in expected.items():
        if gate.get(field) != expected_value:
            failures.append(
                _issue(
                    "human_review_gate_mismatch",
                    f"Human-review gate field {field} does not match",
                    field=field,
                    expected=expected_value,
                    actual=gate.get(field),
                )
            )
    if not isinstance(gate.get("reviewer_ids_sha256"), str) or not gate.get(
        "reviewer_ids_sha256"
    ):
        failures.append(
            _issue(
                "human_review_gate_mismatch",
                "Human-review gate must hash the two blinded reviewer IDs",
                field="reviewer_ids_sha256",
            )
        )
    if not isinstance(gate.get("acceptance_metrics"), dict):
        failures.append(
            _issue(
                "human_review_gate_mismatch",
                "Human-review gate must include acceptance_metrics",
                field="acceptance_metrics",
            )
        )
    return {"valid": not failures, "failures": failures, "gate": gate}


def run_pre_extraction_qa(
    *,
    seed_bases_path: Path,
    generated_variants_path: Path,
    output_json_path: Path,
    output_markdown_path: Path,
    review_jsonl_path: Path,
    required_styles: Sequence[str] = REQUIRED_STYLES,
    seed: int = DEFAULT_SEED,
    min_length_ratio: float = 0.5,
    max_length_ratio: float = 2.5,
    vague_trigger_threshold: int = 3,
    human_review_gate_path: Optional[Path] = None,
) -> Dict[str, Any]:
    seed_bases = read_jsonl(seed_bases_path)
    variants = read_jsonl(generated_variants_path)
    report = audit_style_quality(
        seed_bases,
        variants,
        required_styles,
        min_length_ratio=min_length_ratio,
        max_length_ratio=max_length_ratio,
        vague_trigger_threshold=vague_trigger_threshold,
    )
    report["inputs"] = {
        "seed_bases_jsonl": str(seed_bases_path),
        "generated_variants_jsonl": str(generated_variants_path),
    }
    report["outputs"] = {
        "report_json": str(output_json_path),
        "report_markdown": str(output_markdown_path),
        "human_review_template_jsonl": str(review_jsonl_path),
    }

    review_rows: List[Mapping[str, Any]] = []
    if not report["hard_failures"]:
        try:
            sample = build_human_review_sample(
                seed_bases,
                variants,
                required_styles,
                sample_size=REVIEW_SCENARIO_COUNT,
                seed=seed,
            )
        except ValueError as exc:
            report["hard_failures"].append(
                _issue(
                    "insufficient_review_sample",
                    str(exc),
                    required_scenarios=REVIEW_SCENARIO_COUNT,
                    required_variants=REVIEW_VARIANT_COUNT,
                )
            )
        else:
            review_rows = sample["rows"]
            report["human_review"].update(sample["summary"])
            report["status"] = "pending_human_review"
    if report["hard_failures"]:
        report["human_review"].update(
            {
                "status": "template_not_generated_due_to_hard_failures",
                "template_generated": False,
                "sampled_scenarios": 0,
                "sampled_variants": 0,
                "completed_review_rows": 0,
                "human_audited": False,
            }
        )
    else:
        report["human_review"]["template_generated"] = True
    _finalize_report(report)

    gate_validation = None
    if human_review_gate_path is not None:
        gate_validation = validate_human_review_gate(
            human_review_gate_path,
            generated_variants_path=generated_variants_path,
            generated_variant_rows=len(variants),
        )
        report["human_review_gate"] = {
            "path": str(human_review_gate_path),
            "valid": gate_validation["valid"],
            "failures": gate_validation["failures"],
        }
        if gate_validation["valid"] and not report["hard_failures"]:
            gate = gate_validation["gate"]
            report["human_review"].update(
                {
                    "status": "completed_and_accepted",
                    "completed_review_rows": gate["reviewed_row_count"],
                    "human_audited": True,
                    "reviewer_count": gate["reviewer_count"],
                    "gate_path": str(human_review_gate_path),
                }
            )
            report["status"] = "extraction_ready"
            report["extraction_ready"] = True

    write_jsonl(review_rows, review_jsonl_path)
    write_json(report, output_json_path)
    output_markdown_path.parent.mkdir(parents=True, exist_ok=True)
    output_markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed-bases",
        "--seed-base-jsonl",
        "--seed-manifest",
        dest="seed_bases",
        required=True,
    )
    parser.add_argument(
        "--generated-variants",
        "--variants",
        dest="generated_variants",
        required=True,
    )
    parser.add_argument("--output-json", "--report-json", dest="output_json", required=True)
    parser.add_argument(
        "--output-markdown",
        "--report-markdown",
        dest="output_markdown",
        required=True,
    )
    parser.add_argument("--review-jsonl", required=True)
    parser.add_argument("--required-styles", default=",".join(REQUIRED_STYLES))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--min-length-ratio", type=float, default=0.5)
    parser.add_argument("--max-length-ratio", type=float, default=2.5)
    parser.add_argument("--vague-trigger-threshold", type=int, default=3)
    parser.add_argument("--human-review-gate")
    parser.add_argument("--require-completed-human-review", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report = run_pre_extraction_qa(
        seed_bases_path=Path(args.seed_bases),
        generated_variants_path=Path(args.generated_variants),
        output_json_path=Path(args.output_json),
        output_markdown_path=Path(args.output_markdown),
        review_jsonl_path=Path(args.review_jsonl),
        required_styles=parse_csv(args.required_styles),
        seed=args.seed,
        min_length_ratio=args.min_length_ratio,
        max_length_ratio=args.max_length_ratio,
        vague_trigger_threshold=args.vague_trigger_threshold,
        human_review_gate_path=(
            Path(args.human_review_gate) if args.human_review_gate is not None else None
        ),
    )
    if not args.quiet:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if report["hard_failures"]:
        return 2
    if args.require_completed_human_review and not report["extraction_ready"]:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
