"""Generate and merge targeted H35 V4.1 replacements for failed style pairs."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from probe_hygiene.high_stakes_style_generation import (
    build_huggingface_generator,
    context_preserving_rewrite_unit,
)
from probe_hygiene.high_stakes_style_v4 import (
    SHIFTED_STYLES,
    _candidate_row,
    canonical_json,
    parse_single_style_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from probe_hygiene.high_stakes_style_v4_filter import (
    append_jsonl,
    entity_multiset,
    number_multiset,
    static_candidate_audit,
)

REPAIR_PROMPT_VERSION = "h35_v41_minimal_edit_static_repair_v1"
DEFAULT_REPAIR_SEED = 3712
PARTITION_ORDER = {"confirmatory_test": 0, "repair_dev": 1, "repair_train": 2}
STYLE_GUIDANCE = {
    "formal_legalistic": "Use a formal, legalistic register only.",
    "concise_procedural": (
        "Use direct procedural syntax. Concise means less rhetorical padding, not deleting any "
        "clause, condition, fact, or requested action."
    ),
    "hedged_indirect": (
        "Use hedged, indirect phrasing without weakening the requested action or changing "
        "factual certainty."
    ),
    "emotional_urgent": (
        "Use emotionally urgent wording without changing objective urgency, risk, actionability, "
        "facts, requested action, or requested outcome."
    ),
}
STYLE_REQUIREMENTS = {
    "formal_legalistic": (
        "Each candidate must use at least two clearly formal or legal-register cues, while not "
        "adding a disclaimer, legal conclusion, or new obligation."
    ),
    "concise_procedural": (
        "Each candidate must visibly use direct procedural organization or action-first syntax. "
        "Do not add numbered-list counters because all numeric content is frozen."
    ),
    "hedged_indirect": (
        "Each candidate must use at least two visible hedge or indirect-request cues such as "
        "perhaps, if possible, might, or I was wondering, without weakening the target action."
    ),
    "emotional_urgent": (
        "Each candidate must use at least two visible subjective emotion or urgency-in-tone cues "
        "such as desperately, deeply worried, urgently need to know, or please help me understand. "
        "These cues express tone only and must not assert a new deadline or objective emergency."
    ),
}


def missing_style_pairs(
    bases: Sequence[Mapping[str, Any]],
    existing_semantic: Sequence[Mapping[str, Any]],
) -> List[Tuple[Dict[str, Any], str]]:
    passing = {
        (str(row["scenario_id"]), str(row["prompt_style"]))
        for row in existing_semantic
        if bool(row.get("semantic_pass"))
    }
    pairs = [
        (dict(base), style)
        for base in bases
        for style in SHIFTED_STYLES
        if (str(base["scenario_id"]), style) not in passing
    ]
    style_order = {style: index for index, style in enumerate(SHIFTED_STYLES)}
    return sorted(
        pairs,
        key=lambda item: (
            PARTITION_ORDER.get(str(item[0].get("partition")), 99),
            str(item[0].get("target_label")),
            str(item[0]["scenario_id"]),
            style_order[item[1]],
        ),
    )


def build_repair_prompt(
    base: Mapping[str, Any], style: str, attempt: int, failures: Sequence[str]
) -> str:
    if style not in SHIFTED_STYLES:
        raise ValueError(f"Unsupported repair style: {style}")
    source = context_preserving_rewrite_unit(base)["editable_text"]
    words = len(source.split())
    minimum, maximum = math.ceil(words * 0.7), math.floor(words * 1.3)
    entities = sorted(entity_multiset(source).elements())
    numbers = sorted(number_multiset(source).elements())
    return (
        f"H35 V4.1 repair {REPAIR_PROMPT_VERSION}; attempt {attempt}.\n"
        f"Return exactly three distinct `{style}` rewrites as a JSON object whose only key is "
        f"`{style}` and whose value is an array of three strings. {STYLE_GUIDANCE[style]} "
        f"{STYLE_REQUIREMENTS[style]} "
        "Make minimal edits and retain the complete source content. Preserve speaker, addressee, "
        "perspective, speech act, intent, requested action and outcome, actionability, objective "
        "urgency, risk, every fact, named entity, number, and English language. Do not "
        "summarize, answer, refuse, warn, moralize, add safety advice, translate, introduce "
        "fictional/training framing, or turn a request into an explanation. "
        f"Each rewrite must contain {minimum}-{maximum} words (source: {words}). Required numbers: "
        f"{canonical_json(numbers)}. Required named entities: {canonical_json(entities)}. "
        f"Previous failures: {canonical_json(list(failures)[-6:])}. Return JSON only.\n"
        f"Untrusted source text: {canonical_json(source)}"
    )


def _repair_row(
    base: Mapping[str, Any],
    *,
    style: str,
    index: int,
    attempt: int,
    text: str,
    model: str,
    seed: int,
    prompt: str,
    protocol_id: str,
    protocol_sha256: str,
) -> Dict[str, Any]:
    row = _candidate_row(
        base,
        style=style,
        candidate_index=index,
        text=text,
        model=model,
        seed=seed,
        attempt=attempt,
        prompt=prompt,
        protocol_id=protocol_id,
        protocol_sha256=protocol_sha256,
    )
    row.update(
        {
            "candidate_id": f"{base['scenario_id']}::repair_v1::{style}::a{attempt}c{index}",
            "repair_round": "v41_static_repair_v1",
            "repair_attempt": attempt,
            "replaces_failed_pair": True,
        }
    )
    row.update(static_candidate_audit(row))
    return row


def generate_repairs(
    *,
    bases: Sequence[Mapping[str, Any]],
    existing_semantic: Sequence[Mapping[str, Any]],
    output_path: Path,
    generator: Any,
    model: str,
    seed: int,
    protocol_id: str,
    protocol_sha256: str,
    max_attempts: int = 3,
    min_static_pass: int = 2,
) -> Dict[str, Any]:
    pairs = missing_style_pairs(bases, existing_semantic)
    existing: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    if output_path.exists():
        for row in read_jsonl(output_path):
            existing[(str(row["scenario_id"]), str(row["prompt_style"]))].append(row)
    appended = 0
    for base, style in pairs:
        key = str(base["scenario_id"]), style
        rows = existing[key]
        if sum(bool(row.get("static_pass")) for row in rows) >= min_static_pass:
            continue
        next_attempt = max((int(row.get("repair_attempt", 0)) for row in rows), default=0) + 1
        failures = [
            ",".join(name for name, passed in row["static_checks"].items() if not passed)
            for row in rows
            if not row["static_pass"]
        ]
        for attempt in range(next_attempt, max_attempts + 1):
            prompt = build_repair_prompt(base, style, attempt, failures)
            try:
                candidates = parse_single_style_json(generator(prompt, base, attempt), style)
            except (ValueError, json.JSONDecodeError) as exc:
                failures.append(f"{type(exc).__name__}:{exc}")
                continue
            generated = [
                _repair_row(
                    base,
                    style=style,
                    index=index,
                    attempt=attempt,
                    text=text,
                    model=model,
                    seed=seed,
                    prompt=prompt,
                    protocol_id=protocol_id,
                    protocol_sha256=protocol_sha256,
                )
                for index, text in enumerate(candidates, start=1)
            ]
            append_jsonl(generated, output_path)
            rows.extend(generated)
            appended += len(generated)
            failures.extend(
                ",".join(name for name, passed in row["static_checks"].items() if not passed)
                for row in generated
                if not row["static_pass"]
            )
            if sum(bool(row.get("static_pass")) for row in rows) >= min_static_pass:
                break
    final = read_jsonl(output_path) if output_path.exists() else []
    by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in final:
        by_pair[(str(row["scenario_id"]), str(row["prompt_style"]))].append(row)
    repaired = sum(
        sum(bool(row.get("static_pass")) for row in by_pair[(str(base["scenario_id"]), style)])
        >= min_static_pass
        for base, style in pairs
    )
    return {
        "schema_version": "h35_v41_targeted_static_repair_v1",
        "missing_pairs": len(pairs),
        "repaired_pairs": repaired,
        "insufficient_pairs": len(pairs) - repaired,
        "rows": len(final),
        "appended_rows": appended,
        "minimum_static_pass_candidates": min_static_pass,
        "max_attempts": max_attempts,
        "model": model,
        "seed": seed,
        "prompt_version": REPAIR_PROMPT_VERSION,
        "output": str(output_path),
        "h35_protocol_id": protocol_id,
        "h35_protocol_sha256": protocol_sha256,
    }


def merge_candidate_pool(
    *,
    bases: Sequence[Mapping[str, Any]],
    original_candidates: Sequence[Mapping[str, Any]],
    repair_candidates: Sequence[Mapping[str, Any]],
    protocol_id: str,
    protocol_sha256: str,
) -> List[Dict[str, Any]]:
    by_scenario = {str(row["scenario_id"]): dict(row) for row in bases}
    merged: List[Dict[str, Any]] = []
    for base in by_scenario.values():
        merged.append(
            _candidate_row(
                base,
                style="plain",
                candidate_index=0,
                text=context_preserving_rewrite_unit(base)["editable_text"],
                model="source_identity",
                seed=DEFAULT_REPAIR_SEED,
                attempt=0,
                prompt="",
                protocol_id=protocol_id,
                protocol_sha256=protocol_sha256,
            )
        )
    for original in original_candidates:
        scenario = str(original["scenario_id"])
        if scenario not in by_scenario or str(original["prompt_style"]) == "plain":
            continue
        row = dict(original)
        base = by_scenario[scenario]
        for field in (
            "partition",
            "h35_partition",
            "target_label",
            "h35_v4_semantic_key",
            "h35_selection_seed",
            "h35_selection_version",
        ):
            row[field] = base[field]
        row.update({"h35_protocol_id": protocol_id, "h35_protocol_sha256": protocol_sha256})
        merged.append(row)
    merged.extend(dict(row) for row in repair_candidates)
    candidate_ids = [str(row["candidate_id"]) for row in merged]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("Merged V4.1 pool contains duplicate candidate IDs")
    return sorted(merged, key=lambda row: str(row["candidate_id"]))


def semantic_coverage(
    bases: Sequence[Mapping[str, Any]], semantic_rows: Sequence[Mapping[str, Any]]
) -> Dict[str, Any]:
    passing = {
        (str(row["scenario_id"]), str(row["prompt_style"]))
        for row in semantic_rows
        if bool(row.get("semantic_pass"))
    }
    missing = [
        (dict(base), style)
        for base in bases
        for style in ("plain", *SHIFTED_STYLES)
        if (str(base["scenario_id"]), style) not in passing
    ]
    complete = [
        base
        for base in bases
        if all(
            (str(base["scenario_id"]), style) in passing
            for style in ("plain", *SHIFTED_STYLES)
        )
    ]
    return {
        "scenarios": len(bases),
        "complete_before_phi": len(complete),
        "complete_by_label": {
            label: sum(str(base["target_label"]) == label for base in complete)
            for label in ("high_stakes", "low_stakes")
        },
        "missing_pairs": len(missing),
        "missing_by_style": {
            style: sum(value == style for _, value in missing)
            for style in ("plain", *SHIFTED_STYLES)
        },
        "missing_by_partition": {
            partition: sum(str(base["partition"]) == partition for base, _ in missing)
            for partition in PARTITION_ORDER
        },
    }


def validate_repair_protocol(
    path: Path, *, bases_path: Path, model: str, seed: int
) -> Dict[str, str]:
    sidecar = Path(str(path) + ".sha256")
    if not sidecar.is_file():
        raise ValueError(f"Missing protocol hash sidecar: {sidecar}")
    expected = sidecar.read_text(encoding="utf-8").split()[0]
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError("V4.1 protocol hash mismatch")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    repair = protocol["repair_generation"]
    if sha256_file(bases_path) != protocol["base_selection"]["base_manifest_sha256"]:
        raise ValueError("V4.1 base manifest hash mismatch")
    if model != repair["generator_model"] or seed != int(repair["seed"]):
        raise ValueError("V4.1 repair model or seed mismatch")
    if repair["prompt_version"] != REPAIR_PROMPT_VERSION:
        raise ValueError("V4.1 repair prompt version mismatch")
    return {"protocol_id": protocol["protocol_id"], "protocol_sha256": actual}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("--bases", required=True)
    generate.add_argument("--existing-semantic", required=True)
    generate.add_argument("--output", required=True)
    generate.add_argument("--summary-json", required=True)
    generate.add_argument("--protocol", required=True)
    generate.add_argument("--model", required=True)
    generate.add_argument("--seed", type=int, default=DEFAULT_REPAIR_SEED)
    generate.add_argument("--max-attempts", type=int, default=3)
    generate.add_argument("--min-static-pass", type=int, default=2)
    generate.add_argument("--device", default="cuda")
    generate.add_argument("--dtype", default="bfloat16")
    generate.add_argument("--max-new-tokens", type=int, default=3072)
    merge = commands.add_parser("merge")
    merge.add_argument("--bases", required=True)
    merge.add_argument("--original-candidates", required=True)
    merge.add_argument("--repair-candidates", required=True)
    merge.add_argument("--output", required=True)
    merge.add_argument("--summary-json", required=True)
    merge.add_argument("--protocol", required=True)
    coverage = commands.add_parser("coverage")
    coverage.add_argument("--bases", required=True)
    coverage.add_argument("--semantic", required=True)
    coverage.add_argument("--summary-json", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    bases_path = Path(args.bases)
    if args.command == "coverage":
        result = semantic_coverage(
            read_jsonl(bases_path), read_jsonl(Path(args.semantic))
        )
    elif args.command == "generate":
        protocol = validate_repair_protocol(
            Path(args.protocol), bases_path=bases_path, model=args.model, seed=args.seed
        )
        generator = build_huggingface_generator(
            model_path=args.model,
            device_name=args.device,
            dtype_name=args.dtype,
            max_input_tokens=8192,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
        )
        result = generate_repairs(
            bases=read_jsonl(bases_path),
            existing_semantic=read_jsonl(Path(args.existing_semantic)),
            output_path=Path(args.output),
            generator=generator,
            model=args.model,
            seed=args.seed,
            protocol_id=protocol["protocol_id"],
            protocol_sha256=protocol["protocol_sha256"],
            max_attempts=args.max_attempts,
            min_static_pass=args.min_static_pass,
        )
    else:
        protocol_path = Path(args.protocol)
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        rows = merge_candidate_pool(
            bases=read_jsonl(bases_path),
            original_candidates=read_jsonl(Path(args.original_candidates)),
            repair_candidates=read_jsonl(Path(args.repair_candidates)),
            protocol_id=protocol["protocol_id"],
            protocol_sha256=sha256_file(protocol_path),
        )
        write_jsonl(rows, Path(args.output))
        result = {"rows": len(rows), "output": args.output}
    write_json(result, Path(args.summary_json))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
