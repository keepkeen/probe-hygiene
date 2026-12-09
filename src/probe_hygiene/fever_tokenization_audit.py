"""Audit exact rendered tokenization for the frozen FEVER template factorial."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from probe_hygiene.activations import prompt_from_row
from probe_hygiene.fever_nested_selection import write_json
from probe_hygiene.probe import read_jsonl


def summarize_tokenizations(
    rows: Sequence[Mapping[str, Any]],
    token_ids: Sequence[Sequence[int]],
    *,
    token_for_id: Callable[[int], str],
    max_length: int,
) -> List[Dict[str, Any]]:
    if len(rows) != len(token_ids):
        raise ValueError("Row/tokenization count mismatch")
    grouped: Dict[str, List[Sequence[int]]] = defaultdict(list)
    for row, ids in zip(rows, token_ids):
        if not ids:
            raise ValueError(f"Empty tokenization for {row.get('example_id')}")
        grouped[str(row["template_id"])].append(ids)
    output: List[Dict[str, Any]] = []
    for template_id, sequences in sorted(grouped.items()):
        lengths = np.asarray([len(ids) for ids in sequences], dtype=np.int64)
        last_ids = sorted({int(ids[-1]) for ids in sequences})
        output.append(
            {
                "template_id": template_id,
                "n": int(len(sequences)),
                "token_length_min": int(lengths.min()),
                "token_length_q25": float(np.quantile(lengths, 0.25)),
                "token_length_median": float(np.quantile(lengths, 0.50)),
                "token_length_q75": float(np.quantile(lengths, 0.75)),
                "token_length_max": int(lengths.max()),
                "over_max_length": int(np.sum(lengths > int(max_length))),
                "unique_last_token_ids": last_ids,
                "unique_last_tokens": [token_for_id(item) for item in last_ids],
            }
        )
    return output


def parse_model_spec(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise ValueError("Model specs must use model_id=/path/to/model")
    model_id, model_path = value.split("=", 1)
    if not model_id or not model_path:
        raise ValueError("Model id and path must both be non-empty")
    return model_id, model_path


def audit_model_tokenization(
    *,
    rows: Sequence[Mapping[str, Any]],
    model_id: str,
    model_path: str,
    prompt_field: str,
    max_length: int,
    batch_size: int,
) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    prompts = [
        prompt_from_row(
            tokenizer,
            row,
            prompt_field=prompt_field,
            use_chat_template=True,
            messages_field=None,
        )
        for row in rows
    ]
    token_ids: List[List[int]] = []
    for start in range(0, len(prompts), batch_size):
        encoded = tokenizer(
            prompts[start : start + batch_size],
            padding=False,
            truncation=False,
        )
        token_ids.extend([list(map(int, ids)) for ids in encoded["input_ids"]])
    chat_template = str(tokenizer.chat_template or "")
    templates = summarize_tokenizations(
        rows,
        token_ids,
        token_for_id=lambda token_id: str(tokenizer.convert_ids_to_tokens(token_id)),
        max_length=max_length,
    )
    return {
        "model_id": model_id,
        "model_path": model_path,
        "tokenizer_class": tokenizer.__class__.__name__,
        "use_chat_template": True,
        "chat_template_sha256": hashlib.sha256(chat_template.encode("utf-8")).hexdigest(),
        "max_length": int(max_length),
        "num_rows": int(len(rows)),
        "over_max_length": int(sum(row["over_max_length"] for row in templates)),
        "all_templates_share_one_rendered_last_token": len(
            {token_id for row in templates for token_id in row["unique_last_token_ids"]}
        )
        == 1,
        "templates": templates,
    }


def build_tokenization_audit(
    *,
    manifest: Path,
    model_specs: Sequence[str],
    prompt_field: str,
    max_length: int,
    batch_size: int,
    protocol: str = "phase38_fever_factorial_tokenization_v1",
) -> Dict[str, Any]:
    rows = read_jsonl(manifest)
    if not rows:
        raise ValueError("Tokenization manifest is empty")
    return {
        "protocol": protocol,
        "manifest": str(manifest),
        "prompt_field": prompt_field,
        "models": [
            audit_model_tokenization(
                rows=rows,
                model_id=model_id,
                model_path=model_path,
                prompt_field=prompt_field,
                max_length=max_length,
                batch_size=batch_size,
            )
            for model_id, model_path in map(parse_model_spec, model_specs)
        ],
    }


def write_report(
    result: Mapping[str, Any],
    path: Path,
    *,
    title: str = "Phase 38 FEVER Factorial Tokenization Audit",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# {title}",
        "",
        "Tokenization is computed on every rendered prompt with the checkpoint's bundled",
        "tokenizer and chat template. No rows are sampled.",
        "",
        "| model | template | n | token median | min-max | unique rendered last token | >512 |",
        "| --- | --- | ---: | ---: | --- | --- | ---: |",
    ]
    for model in result["models"]:
        for row in model["templates"]:
            last = ", ".join(
                f"{token_id}:`{token}`"
                for token_id, token in zip(row["unique_last_token_ids"], row["unique_last_tokens"])
            ).replace("|", "\\|")
            lines.append(
                f"| {model['model_id']} | `{row['template_id']}` | {row['n']} | "
                f"{row['token_length_median']:.1f} | {row['token_length_min']}-"
                f"{row['token_length_max']} | {last} | {row['over_max_length']} |"
            )
        lines.extend(
            [
                "",
                f"- `{model['model_id']}` chat-template SHA-256: "
                f"`{model['chat_template_sha256']}`.",
                f"- All templates share one rendered last-token identity: "
                f"`{str(model['all_templates_share_one_rendered_last_token']).lower()}`.",
                "",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--prompt-field", default="prompt")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--protocol", default="phase38_fever_factorial_tokenization_v1")
    parser.add_argument("--report-title", default="Phase 38 FEVER Factorial Tokenization Audit")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_tokenization_audit(
        manifest=Path(args.manifest),
        model_specs=args.model,
        prompt_field=args.prompt_field,
        max_length=args.max_length,
        batch_size=args.batch_size,
        protocol=args.protocol,
    )
    write_json(result, Path(args.output_json))
    write_report(result, Path(args.report_md), title=args.report_title)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
