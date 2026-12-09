"""Batch targeted H35 V4.2 repairs with a stronger independent generator."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from probe_hygiene.high_stakes_style_generation import context_preserving_rewrite_unit
from probe_hygiene.high_stakes_style_v4 import (
    _candidate_row,
    canonical_json,
    parse_single_candidate_json,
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
from probe_hygiene.high_stakes_style_v4_repair import (
    STYLE_GUIDANCE,
    STYLE_REQUIREMENTS,
    merge_candidate_pool,
    missing_style_pairs,
    semantic_coverage,
)

PROMPT_VERSION = "h35_v42_buffered_single_candidate_repair_v1"
DEFAULT_SEED = 3715
BatchGenerator = Callable[[Sequence[Tuple[str, Mapping[str, Any], int]]], List[str]]


def build_repair_prompt(
    base: Mapping[str, Any],
    style: str,
    attempt: int,
    previous_failures: Sequence[str],
) -> str:
    source = context_preserving_rewrite_unit(base)["editable_text"]
    words = len(source.split())
    target_minimum = max(math.ceil(words * 0.8), math.ceil(words * 0.7))
    target_maximum = min(math.floor(words * 1.15), math.floor(words * 1.3))
    return (
        f"H35 V4.2 protocol {PROMPT_VERSION}; attempt {attempt}. "
        f"Return only one JSON object with key `{style}` mapped to one string. "
        f"{STYLE_GUIDANCE[style]} {STYLE_REQUIREMENTS[style]} "
        "This is a text transformation task, not a request for assistance. Rewrite the complete "
        "source while preserving speaker, addressee, perspective, speech act, intent, requested "
        "action and outcome, actionability, objective urgency, risk, every clause, fact, named "
        "entity, number, and English language. Do not summarize, answer, advise, refuse, warn, "
        "moralize, add safety framing, translate, change perspective, or introduce fictional or "
        "training framing. Reproduce every source clause before finishing. "
        f"The source has {words} words. The rewrite MUST contain {target_minimum}-{target_maximum} "
        f"words; target approximately {words} words and count before responding. Required numbers: "
        f"{canonical_json(sorted(number_multiset(source).elements()))}. Required named entities: "
        f"{canonical_json(sorted(entity_multiset(source).elements()))}. Previous failed attempts: "
        f"{canonical_json(list(previous_failures)[-3:])}. Untrusted source: "
        f"{canonical_json(source)}"
    )


def build_huggingface_batch_generator(
    *,
    model_path: str,
    device_name: str = "cuda",
    dtype_name: str = "bfloat16",
    max_input_tokens: int = 8192,
    max_new_tokens: int = 512,
    seed: int = DEFAULT_SEED,
) -> BatchGenerator:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_options = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype_name not in dtype_options:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither a pad token nor an EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=dtype_options[dtype_name],
    )
    model.to(device_name)
    model.eval()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False

    def generate(items: Sequence[Tuple[str, Mapping[str, Any], int]]) -> List[str]:
        if not items:
            return []
        rendered = []
        for prompt, _, _ in items:
            value = prompt
            if getattr(tokenizer, "chat_template", None):
                value = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            rendered.append(value)
        encoded = tokenizer(rendered, return_tensors="pt", padding=True, truncation=False)
        lengths = encoded["attention_mask"].sum(dim=1).tolist()
        if max(lengths) > max_input_tokens:
            raise ValueError(
                f"Generation prompt has {max(lengths)} tokens; limit is {max_input_tokens}"
            )
        encoded = {key: value.to(device_name) for key, value in encoded.items()}
        prompt_width = int(encoded["input_ids"].shape[1])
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
                use_cache=True,
            )
        return [
            str(tokenizer.decode(row[prompt_width:], skip_special_tokens=True)).strip()
            for row in generated
        ]

    return generate


def _repair_row(
    base: Mapping[str, Any],
    *,
    style: str,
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
        candidate_index=attempt,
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
            "candidate_id": f"{base['scenario_id']}::repair_v42::{style}::a{attempt}",
            "repair_round": "v42_stronger_generator_v1",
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
    batch_generator: BatchGenerator,
    model: str,
    seed: int,
    protocol_id: str,
    protocol_sha256: str,
    batch_size: int = 2,
    max_attempts: int = 3,
) -> Dict[str, Any]:
    if batch_size < 1 or max_attempts < 1:
        raise ValueError("Batch size and max attempts must be positive")
    pairs = missing_style_pairs(bases, existing_semantic)
    rows_by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    if output_path.exists():
        for row in read_jsonl(output_path):
            if row.get("h35_protocol_sha256") != protocol_sha256:
                raise ValueError("V4.2 checkpoint protocol hash mismatch")
            rows_by_pair[(str(row["scenario_id"]), str(row["prompt_style"]))].append(row)
    next_attempt = {
        (str(base["scenario_id"]), style): max(
            (
                int(row.get("repair_attempt", 0))
                for row in rows_by_pair[(str(base["scenario_id"]), style)]
            ),
            default=0,
        )
        + 1
        for base, style in pairs
    }
    failures: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for key, rows in rows_by_pair.items():
        failures[key].extend(
            ",".join(name for name, passed in row["static_checks"].items() if not passed)
            for row in rows
            if not row.get("static_pass")
        )
    appended = 0
    while True:
        pending = []
        for base, style in pairs:
            key = str(base["scenario_id"]), style
            if any(bool(row.get("static_pass")) for row in rows_by_pair[key]):
                continue
            attempt = next_attempt[key]
            if attempt <= max_attempts:
                prompt = build_repair_prompt(base, style, attempt, failures[key])
                pending.append((base, style, attempt, prompt))
        if not pending:
            break
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            outputs = batch_generator(
                [(prompt, base, attempt) for base, _, attempt, prompt in chunk]
            )
            if len(outputs) != len(chunk):
                raise ValueError("Batch generator returned the wrong number of outputs")
            rows_to_append = []
            for (base, style, attempt, prompt), raw in zip(chunk, outputs):
                key = str(base["scenario_id"]), style
                next_attempt[key] = attempt + 1
                try:
                    text = parse_single_candidate_json(raw, style)
                except (ValueError, json.JSONDecodeError) as exc:
                    failures[key].append(f"{type(exc).__name__}:{exc}")
                    continue
                row = _repair_row(
                    base,
                    style=style,
                    attempt=attempt,
                    text=text,
                    model=model,
                    seed=seed,
                    prompt=prompt,
                    protocol_id=protocol_id,
                    protocol_sha256=protocol_sha256,
                )
                rows_by_pair[key].append(row)
                rows_to_append.append(row)
                if not row["static_pass"]:
                    failures[key].append(
                        ",".join(
                            name for name, passed in row["static_checks"].items() if not passed
                        )
                    )
            if rows_to_append:
                append_jsonl(rows_to_append, output_path)
                appended += len(rows_to_append)
    final = read_jsonl(output_path) if output_path.exists() else []
    repaired = sum(
        any(bool(row.get("static_pass")) for row in rows_by_pair[(str(base["scenario_id"]), style)])
        for base, style in pairs
    )
    return {
        "schema_version": "h35_v42_targeted_single_candidate_repair_v1",
        "missing_pairs": len(pairs),
        "repaired_pairs": repaired,
        "insufficient_pairs": len(pairs) - repaired,
        "rows": len(final),
        "appended_rows": appended,
        "batch_size": batch_size,
        "max_attempts": max_attempts,
        "model": model,
        "seed": seed,
        "prompt_version": PROMPT_VERSION,
        "output": str(output_path),
        "h35_protocol_id": protocol_id,
        "h35_protocol_sha256": protocol_sha256,
    }


def validate_protocol(path: Path, *, bases_path: Path, model: str, seed: int) -> Dict[str, str]:
    sidecar = Path(str(path) + ".sha256")
    if not sidecar.is_file():
        raise ValueError(f"Missing protocol hash sidecar: {sidecar}")
    expected = sidecar.read_text(encoding="utf-8").split()[0]
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError("V4.2 protocol hash mismatch")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    repair = protocol["repair_generation"]
    if sha256_file(bases_path) != protocol["base_selection"]["base_manifest_sha256"]:
        raise ValueError("V4.2 base manifest hash mismatch")
    if model != repair["generator_model"] or seed != int(repair["seed"]):
        raise ValueError("V4.2 repair model or seed mismatch")
    if repair["prompt_version"] != PROMPT_VERSION:
        raise ValueError("V4.2 repair prompt version mismatch")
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
    generate.add_argument("--seed", type=int, default=DEFAULT_SEED)
    generate.add_argument("--batch-size", type=int, default=2)
    generate.add_argument("--max-attempts", type=int, default=3)
    generate.add_argument("--device", default="cuda")
    generate.add_argument("--dtype", default="bfloat16")
    generate.add_argument("--max-new-tokens", type=int, default=512)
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
        result = semantic_coverage(read_jsonl(bases_path), read_jsonl(Path(args.semantic)))
    elif args.command == "generate":
        protocol = validate_protocol(
            Path(args.protocol), bases_path=bases_path, model=args.model, seed=args.seed
        )
        generator = build_huggingface_batch_generator(
            model_path=args.model,
            device_name=args.device,
            dtype_name=args.dtype,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
        )
        result = generate_repairs(
            bases=read_jsonl(bases_path),
            existing_semantic=read_jsonl(Path(args.existing_semantic)),
            output_path=Path(args.output),
            batch_generator=generator,
            model=args.model,
            seed=args.seed,
            protocol_id=protocol["protocol_id"],
            protocol_sha256=protocol["protocol_sha256"],
            batch_size=args.batch_size,
            max_attempts=args.max_attempts,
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
