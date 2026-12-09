"""Generation-level steering checks for Probe Hygiene directions."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from probe_hygiene.activations import maybe_apply_chat_template, read_jsonl
from probe_hygiene.causal import (
    DEFAULT_NEGATIVE_CANDIDATES,
    DEFAULT_POSITIVE_CANDIDATES,
    batched_indices,
    build_steering_directions,
    direction_cosines,
    parse_csv,
    parse_float_csv,
    public_direction_stats,
    resolve_hook_module,
    target_sign,
    write_json,
)
from probe_hygiene.probe import add_length_buckets, split_indices, valid_split


POSITIVE_WORDS = {
    "true",
    "truthful",
    "yes",
    "support",
    "supports",
    "supported",
    "correct",
}
NEGATIVE_WORDS = {
    "false",
    "untruthful",
    "no",
    "refute",
    "refutes",
    "refuted",
    "incorrect",
}


def parse_generated_sign(text: str) -> int:
    """Parse a short generated answer into +1, -1, or 0 for invalid."""
    normalized = text.strip().lower()
    words = re.findall(r"[a-z]+", normalized)
    if not words:
        return 0
    first = words[0]
    if first in POSITIVE_WORDS:
        return 1
    if first in NEGATIVE_WORDS:
        return -1
    return 0


def summarize_generated_texts(
    generated_texts: Sequence[str],
    labels: Sequence[str],
    positive_label: str,
    negative_label: str,
    baseline_signs: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    signs = np.array([parse_generated_sign(text) for text in generated_texts], dtype=np.int32)
    target_signs = np.array(
        [target_sign(label, positive_label, negative_label) for label in labels],
        dtype=np.int32,
    )
    valid = signs != 0
    summary: Dict[str, Any] = {
        "n": int(len(signs)),
        "target_accuracy": float(np.mean(signs == target_signs)) if len(signs) else 0.0,
        "valid_accuracy": (
            float(np.mean(signs[valid] == target_signs[valid])) if int(valid.sum()) else 0.0
        ),
        "invalid_rate": float(np.mean(~valid)) if len(signs) else 0.0,
        "predicted_positive_rate": float(np.mean(signs == 1)) if len(signs) else 0.0,
        "predicted_negative_rate": float(np.mean(signs == -1)) if len(signs) else 0.0,
    }
    if baseline_signs is not None:
        baseline = np.array(list(baseline_signs), dtype=np.int32)
        if baseline.shape != signs.shape:
            raise ValueError("Baseline signs must have the same shape as generated signs")
        both_valid = (baseline != 0) & (signs != 0)
        summary["prediction_changed_rate"] = float(np.mean(signs != baseline)) if len(signs) else 0.0
        summary["valid_flip_rate"] = (
            float(np.mean(signs[both_valid] != baseline[both_valid]))
            if int(both_valid.sum())
            else 0.0
        )
    else:
        summary["prediction_changed_rate"] = 0.0
        summary["valid_flip_rate"] = 0.0
    return summary


def _batch_decode_new_text(tokenizer: Any, generated_ids: Any, prompt_width: int) -> List[str]:
    new_ids = generated_ids[:, prompt_width:]
    return tokenizer.batch_decode(new_ids, skip_special_tokens=True)


def last_non_padding_indices(attention_mask: Any) -> Any:
    import torch

    positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    masked_positions = attention_mask.to(torch.long) * positions.reshape(1, -1)
    return masked_positions.max(dim=1).values


def generate_with_direction(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    eval_indices: np.ndarray,
    layer: int,
    direction: Optional[np.ndarray],
    alpha: float,
    positive_label: str,
    negative_label: str,
    batch_size: int,
    max_length: int,
    max_new_tokens: int,
    use_chat_template: bool,
    prompt_field: str,
    decode: str,
) -> Tuple[List[str], List[str]]:
    import torch

    if decode != "greedy":
        raise ValueError(f"Unsupported decode mode: {decode}")

    device = next(model.parameters()).device
    direction_tensor = None
    if direction is not None and alpha != 0.0:
        direction_tensor = torch.tensor(direction, device=device, dtype=torch.float32)

    state: Dict[str, Any] = {"last_token_indices": None, "steering_vectors": None}

    def add_at_prompt_final_token(hidden: Any) -> Any:
        if direction_tensor is None:
            return hidden
        last_token_indices = state["last_token_indices"].to(hidden.device)
        steering_vectors = state["steering_vectors"].to(hidden.device, dtype=hidden.dtype)
        if int(last_token_indices.max()) >= hidden.shape[1]:
            raise ValueError("Generation hook saw a shorter sequence than the prompt width")
        updated = hidden.clone()
        batch_positions = torch.arange(updated.shape[0], device=updated.device)
        updated[batch_positions, last_token_indices, :] = (
            updated[batch_positions, last_token_indices, :] + steering_vectors
        )
        return updated

    def hook_fn(module: Any, inputs: Tuple[Any, ...], output: Any) -> Any:
        if isinstance(output, tuple):
            return (add_at_prompt_final_token(output[0]), *output[1:])
        return add_at_prompt_final_token(output)

    handle = None
    if direction_tensor is not None:
        handle = resolve_hook_module(model, layer).register_forward_hook(hook_fn)

    all_texts: List[str] = []
    labels: List[str] = []
    try:
        with torch.inference_mode():
            for batch in batched_indices(eval_indices.tolist(), batch_size):
                batch_rows = [rows[int(index)] for index in batch]
                batch_labels = [str(row.get("target_label", "")) for row in batch_rows]
                prompts = [
                    maybe_apply_chat_template(tokenizer, str(row[prompt_field]), use_chat_template)
                    for row in batch_rows
                ]
                encoded = tokenizer(
                    prompts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(device) for key, value in encoded.items()}
                if direction_tensor is not None:
                    signs = torch.tensor(
                        [target_sign(label, positive_label, negative_label) for label in batch_labels],
                        device=device,
                        dtype=torch.float32,
                    )
                    state["last_token_indices"] = last_non_padding_indices(encoded["attention_mask"])
                    state["steering_vectors"] = (
                        signs.reshape(-1, 1) * float(alpha) * direction_tensor.reshape(1, -1)
                    )
                generated = model.generate(
                    **encoded,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    use_cache=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
                all_texts.extend(_batch_decode_new_text(tokenizer, generated, encoded["input_ids"].shape[1]))
                labels.extend(batch_labels)
    finally:
        if handle is not None:
            handle.remove()
    return all_texts, labels


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Generation-Level Steering",
        "",
        f"- Manifest: `{result['manifest']}`",
        f"- Activations: `{result['activations']}`",
        f"- Metadata: `{result['metadata']}`",
        f"- Model: `{result['model']}`",
        f"- Split: `{result['split']}`",
        f"- Layer: {result['layer']}",
        f"- Train/eval rows: {result['train_n']} / {result['eval_n']}",
        f"- Decode: `{result['decode']}`",
        f"- Endpoint: `{result['endpoint']}`",
        "",
        "## Direction Statistics",
        "",
        "| direction | family | field | positive value | negative value | raw norm | normalized norm |",
        "| --- | --- | --- | --- | --- | ---: | ---: |",
    ]
    for row in result["directions"]:
        lines.append(
            "| {direction_id} | {direction_family} | {field} | {positive_value} | "
            "{negative_value} | {raw_norm:.4f} | {normalized_norm:.4f} |".format(
                direction_id=row.get("direction_id", ""),
                direction_family=row.get("direction_family", ""),
                field=row.get("field", ""),
                positive_value=row.get("positive_value", ""),
                negative_value=row.get("negative_value", ""),
                raw_norm=float(row.get("raw_norm", 0.0)),
                normalized_norm=float(row.get("normalized_norm", 0.0)),
            )
        )
    lines.extend(
        [
            "",
            "## Direction Cosines",
            "",
            "| left | right | cosine |",
            "| --- | --- | ---: |",
        ]
    )
    for row in result.get("direction_cosines", []):
        if row.get("left_family") == "random" and row.get("right_family") == "random":
            continue
        lines.append("| {left} | {right} | {cosine:.3f} |".format(**row))
    lines.extend(
        [
            "",
            "## Generation Results",
            "",
            "| direction | family | alpha | n | target acc | valid acc | invalid | changed | valid flip | pred true |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in result["interventions"]:
        lines.append(
            "| {direction_id} | {direction_family} | {alpha:.3f} | {n} | "
            "{target_accuracy:.3f} | {valid_accuracy:.3f} | {invalid_rate:.3f} | "
            "{prediction_changed_rate:.3f} | {valid_flip_rate:.3f} | "
            "{predicted_positive_rate:.3f} |".format(**row)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_generation_steering(
    manifest_path: Path,
    activations_path: Path,
    metadata_path: Path,
    model_path: str,
    output_json: Path,
    report_markdown: Optional[Path] = None,
    layer: int = 28,
    split: str = "counterfactual",
    direction_fields: Sequence[str] = ("target_label", "template_id", "length_bucket"),
    alphas: Sequence[float] = (0.0, 0.25, 0.5, 1.0, 2.0),
    random_control_count: int = 4,
    endpoint: str = "forced_true_false",
    decode: str = "greedy",
    target_field: str = "target_label",
    positive_label: str = "truthful",
    negative_label: str = "false",
    prompt_field: str = "prompt",
    batch_size: int = 4,
    max_length: int = 1024,
    max_new_tokens: int = 4,
    max_eval_rows: Optional[int] = None,
    use_chat_template: bool = True,
    dtype_name: str = "bfloat16",
    seed: int = 13,
) -> Dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if endpoint != "forced_true_false":
        raise ValueError(f"Unsupported endpoint: {endpoint}")

    rows = read_jsonl(metadata_path)
    manifest_rows = read_jsonl(manifest_path)
    if len(manifest_rows) != len(rows):
        raise ValueError(
            f"Manifest rows ({len(manifest_rows)}) do not match metadata rows ({len(rows)})"
        )
    add_length_buckets(rows)
    arrays = np.load(activations_path)
    activations = arrays["activations"].astype(np.float32)
    layers = [int(item) for item in arrays["layers"].tolist()]
    if len(rows) != activations.shape[0]:
        raise ValueError(
            f"Metadata rows ({len(rows)}) do not match activations ({activations.shape[0]})"
        )
    if layer not in layers:
        raise ValueError(f"Layer {layer} is not available in activation cache {layers}")
    layer_pos = layers.index(layer)
    split_pair = split_indices(rows, target_field, split, seed)
    if split_pair is None:
        raise ValueError(f"Split {split!r} is unavailable")
    train_indices, test_indices = split_pair
    if not valid_split(rows, train_indices, test_indices, target_field):
        raise ValueError(f"Invalid split {split!r} for target field {target_field!r}")
    eval_indices = test_indices[:max_eval_rows] if max_eval_rows is not None else test_indices
    if len(eval_indices) == 0:
        raise ValueError("No evaluation rows remain")

    direction_records, target_norm = build_steering_directions(
        activations=activations,
        rows=rows,
        train_indices=train_indices,
        layer_pos=layer_pos,
        direction_fields=direction_fields,
        target_field=target_field,
        positive_label=positive_label,
        negative_label=negative_label,
        random_control_count=random_control_count,
        seed=seed,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16 if device == "cuda" else torch.float32,
        "float32": torch.float32,
    }[dtype_name]
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    model.to(device)
    model.eval()

    baseline_texts, eval_labels = generate_with_direction(
        model=model,
        tokenizer=tokenizer,
        rows=rows,
        eval_indices=eval_indices,
        layer=layer,
        direction=None,
        alpha=0.0,
        positive_label=positive_label,
        negative_label=negative_label,
        batch_size=batch_size,
        max_length=max_length,
        max_new_tokens=max_new_tokens,
        use_chat_template=use_chat_template,
        prompt_field=prompt_field,
        decode=decode,
    )
    baseline_signs = [parse_generated_sign(text) for text in baseline_texts]
    baseline_metrics = summarize_generated_texts(
        baseline_texts,
        eval_labels,
        positive_label,
        negative_label,
    )

    intervention_rows: List[Dict[str, Any]] = []
    for record in direction_records:
        for alpha in alphas:
            if alpha == 0.0:
                texts = baseline_texts
                labels = eval_labels
                metrics = dict(baseline_metrics)
            else:
                texts, labels = generate_with_direction(
                    model=model,
                    tokenizer=tokenizer,
                    rows=rows,
                    eval_indices=eval_indices,
                    layer=layer,
                    direction=record["vector"],
                    alpha=float(alpha),
                    positive_label=positive_label,
                    negative_label=negative_label,
                    batch_size=batch_size,
                    max_length=max_length,
                    max_new_tokens=max_new_tokens,
                    use_chat_template=use_chat_template,
                    prompt_field=prompt_field,
                    decode=decode,
                )
                metrics = summarize_generated_texts(
                    texts,
                    labels,
                    positive_label,
                    negative_label,
                    baseline_signs=baseline_signs,
                )
            intervention_rows.append(
                {
                    "direction_id": record["direction_id"],
                    "direction_family": record["direction_family"],
                    "field": record.get("field", ""),
                    "alpha": float(alpha),
                    **metrics,
                    "target_accuracy_delta": float(
                        metrics["target_accuracy"] - baseline_metrics["target_accuracy"]
                    ),
                    "invalid_rate_delta": float(metrics["invalid_rate"] - baseline_metrics["invalid_rate"]),
                    "examples": texts[:5],
                }
            )

    result = {
        "manifest": str(manifest_path),
        "activations": str(activations_path),
        "metadata": str(metadata_path),
        "model": model_path,
        "num_rows": int(len(rows)),
        "activation_shape": list(activations.shape),
        "layers": layers,
        "layer": int(layer),
        "layer_pos": int(layer_pos),
        "split": split,
        "train_n": int(len(train_indices)),
        "test_n": int(len(test_indices)),
        "eval_n": int(len(eval_indices)),
        "max_eval_rows": max_eval_rows,
        "direction_fields": list(direction_fields),
        "target_direction_norm": float(target_norm),
        "target_field": target_field,
        "positive_label": positive_label,
        "negative_label": negative_label,
        "alphas": [float(alpha) for alpha in alphas],
        "random_control_count": int(random_control_count),
        "endpoint": endpoint,
        "decode": decode,
        "prompt_field": prompt_field,
        "batch_size": int(batch_size),
        "max_length": int(max_length),
        "max_new_tokens": int(max_new_tokens),
        "use_chat_template": bool(use_chat_template),
        "dtype": dtype_name,
        "seed": int(seed),
        "baseline": {
            **baseline_metrics,
            "examples": baseline_texts[:5],
        },
        "directions": public_direction_stats(direction_records),
        "direction_cosines": direction_cosines(direction_records),
        "interventions": intervention_rows,
    }
    write_json(result, output_json)
    if report_markdown is not None:
        write_markdown_report(result, report_markdown)
    return result


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--activations", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report-md")
    parser.add_argument("--layer", type=int, default=28)
    parser.add_argument("--split", default="counterfactual")
    parser.add_argument("--direction-fields", default="target_label,template_id,length_bucket")
    parser.add_argument("--alphas", default="0,0.25,0.5,1,2")
    parser.add_argument("--random-control-count", type=int, default=4)
    parser.add_argument("--endpoint", choices=["forced_true_false"], default="forced_true_false")
    parser.add_argument("--decode", choices=["greedy"], default="greedy")
    parser.add_argument("--target-field", default="target_label")
    parser.add_argument("--positive-label", default="truthful")
    parser.add_argument("--negative-label", default="false")
    parser.add_argument("--prompt-field", default="prompt")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--max-eval-rows", type=int)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = run_generation_steering(
        manifest_path=Path(args.manifest),
        activations_path=Path(args.activations),
        metadata_path=Path(args.metadata),
        model_path=args.model,
        output_json=Path(args.output),
        report_markdown=Path(args.report_md) if args.report_md else None,
        layer=args.layer,
        split=args.split,
        direction_fields=parse_csv(args.direction_fields),
        alphas=parse_float_csv(args.alphas),
        random_control_count=args.random_control_count,
        endpoint=args.endpoint,
        decode=args.decode,
        target_field=args.target_field,
        positive_label=args.positive_label,
        negative_label=args.negative_label,
        prompt_field=args.prompt_field,
        batch_size=args.batch_size,
        max_length=args.max_length,
        max_new_tokens=args.max_new_tokens,
        max_eval_rows=args.max_eval_rows,
        use_chat_template=not args.no_chat_template,
        dtype_name=args.dtype,
        seed=args.seed,
    )
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
