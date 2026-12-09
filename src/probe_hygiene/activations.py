"""Extract prompt hidden states for Probe Hygiene manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def write_jsonl(rows: Iterable[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_json_atomic(value: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def parse_layer_spec(layer_spec: str) -> List[int]:
    layers: List[int] = []
    for raw_part in layer_spec.split(","):
        part = raw_part.strip()
        if not part:
            continue
        layers.append(int(part))
    if not layers:
        raise ValueError("At least one layer must be requested")
    return layers


def normalize_layers(requested_layers: Sequence[int], num_hidden_state_tensors: int) -> List[int]:
    normalized: List[int] = []
    for layer in requested_layers:
        resolved = layer
        if layer < 0:
            resolved = num_hidden_state_tensors + layer
        if resolved < 0 or resolved >= num_hidden_state_tensors:
            raise ValueError(
                f"Layer {layer} resolves to {resolved}, but hidden_states has "
                f"{num_hidden_state_tensors} tensors"
            )
        normalized.append(resolved)
    return normalized


def maybe_apply_chat_template(tokenizer: Any, prompt: str, use_chat_template: bool) -> str:
    if not use_chat_template:
        return prompt
    if not hasattr(tokenizer, "apply_chat_template") or tokenizer.chat_template is None:
        return prompt
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def prompt_from_row(
    tokenizer: Any,
    row: Mapping[str, Any],
    prompt_field: str,
    use_chat_template: bool,
    messages_field: Optional[str] = None,
) -> str:
    if messages_field:
        raw_messages = row.get(messages_field)
        if raw_messages:
            messages = json.loads(str(raw_messages))
            if not isinstance(messages, list):
                raise ValueError(f"{messages_field} must decode to a list of chat messages")
            if (
                use_chat_template
                and hasattr(tokenizer, "apply_chat_template")
                and tokenizer.chat_template
            ):
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            return "\n".join(
                f"{str(message.get('role', 'unknown'))}: {str(message.get('content', ''))}"
                for message in messages
                if isinstance(message, Mapping)
            )
    return maybe_apply_chat_template(tokenizer, str(row[prompt_field]), use_chat_template)


def batched(items: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


SUPPORTED_REPRESENTATIONS = {
    "last_prompt_token",
    "mean_prompt",
    "claim_final_token",
    "mean_claim",
}


def parse_representation_spec(value: str) -> List[str]:
    representations = [part.strip() for part in value.split(",") if part.strip()]
    if not representations:
        raise ValueError("At least one representation must be requested")
    unknown = sorted(set(representations) - SUPPORTED_REPRESENTATIONS)
    if unknown:
        raise ValueError(f"Unknown representations: {unknown}")
    if len(set(representations)) != len(representations):
        raise ValueError("Representations must be unique")
    return representations


def rendered_char_span(
    *,
    rendered_prompt: str,
    row: Mapping[str, Any],
    prompt_field: str,
    span_start_field: str,
    span_end_field: str,
) -> Tuple[int, int]:
    raw_prompt = str(row[prompt_field])
    raw_start = int(row[span_start_field])
    raw_end = int(row[span_end_field])
    if raw_start < 0 or raw_end <= raw_start or raw_end > len(raw_prompt):
        raise ValueError(f"Invalid source character span [{raw_start}, {raw_end})")
    wrapper_start = rendered_prompt.find(raw_prompt)
    if wrapper_start < 0:
        raise ValueError("Rendered chat prompt does not contain the source prompt verbatim")
    if rendered_prompt.find(raw_prompt, wrapper_start + 1) >= 0:
        raise ValueError("Rendered chat prompt contains the source prompt more than once")
    return wrapper_start + raw_start, wrapper_start + raw_end


def token_span_mask(
    offset_mapping: Any,
    attention_mask: Any,
    char_spans: Sequence[Tuple[int, int]],
) -> Any:
    import torch

    offsets = torch.as_tensor(offset_mapping)
    attention = torch.as_tensor(attention_mask, dtype=torch.bool)
    if offsets.ndim != 3 or offsets.shape[-1] != 2:
        raise ValueError("offset_mapping must have shape [batch, sequence, 2]")
    if attention.shape != offsets.shape[:2]:
        raise ValueError("attention_mask and offset_mapping shapes do not align")
    if len(char_spans) != offsets.shape[0]:
        raise ValueError("One character span is required per batch row")
    starts = offsets[:, :, 0]
    ends = offsets[:, :, 1]
    span_starts = torch.tensor([item[0] for item in char_spans]).unsqueeze(1)
    span_ends = torch.tensor([item[1] for item in char_spans]).unsqueeze(1)
    valid_offsets = ends > starts
    mask = attention & valid_offsets & (ends > span_starts) & (starts < span_ends)
    missing = torch.where(mask.sum(dim=1) == 0)[0].tolist()
    if missing:
        raise ValueError(f"Character span has no aligned token for batch rows {missing}")
    return mask


def pool_prompt_hidden_states(
    layer_hidden: Any,
    attention_mask: Any,
    representation: str,
    span_mask: Optional[Any] = None,
) -> Any:
    """Pool prompt hidden states according to a supported representation."""
    if representation == "last_prompt_token":
        import torch

        last_token_indices = attention_mask.sum(dim=1) - 1
        batch_positions = torch.arange(layer_hidden.shape[0], device=layer_hidden.device)
        return layer_hidden[
            batch_positions,
            last_token_indices,
            :,
        ]
    if representation == "mean_prompt":
        weights = attention_mask.to(layer_hidden.dtype).unsqueeze(-1)
        denom = weights.sum(dim=1).clamp_min(1.0)
        return (layer_hidden * weights).sum(dim=1) / denom
    if representation in {"claim_final_token", "mean_claim"}:
        if span_mask is None:
            raise ValueError(f"{representation} requires a token span mask")
        import torch

        mask = span_mask.to(device=layer_hidden.device, dtype=torch.bool)
        if mask.shape != layer_hidden.shape[:2]:
            raise ValueError("span_mask and hidden-state shapes do not align")
        if torch.any(mask.sum(dim=1) == 0):
            raise ValueError("Every row must contain at least one claim token")
        if representation == "claim_final_token":
            positions = torch.arange(mask.shape[1], device=mask.device).unsqueeze(0)
            final_indices = torch.where(mask, positions, -1).max(dim=1).values
            batch_positions = torch.arange(layer_hidden.shape[0], device=layer_hidden.device)
            return layer_hidden[batch_positions, final_indices, :]
        weights = mask.to(layer_hidden.dtype).unsqueeze(-1)
        return (layer_hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
    raise ValueError(f"Unknown representation: {representation}")


def extract_activations(
    manifest_path: Path,
    model_path: str,
    output_npz: Path,
    metadata_output: Optional[Path] = None,
    layer_spec: str = "0,8,16,-1",
    prompt_field: str = "prompt",
    max_rows: Optional[int] = None,
    batch_size: int = 4,
    max_length: int = 1024,
    use_chat_template: bool = True,
    dtype_name: str = "bfloat16",
    representation: str = "last_prompt_token",
    messages_field: Optional[str] = None,
    fail_on_truncation: bool = False,
    span_start_field: str = "claim_char_start",
    span_end_field: str = "claim_char_end",
    storage: str = "npz",
    resume: bool = False,
    reuse_manifest_metadata: bool = False,
) -> Dict[str, Any]:
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = read_jsonl(manifest_path)
    if max_rows is not None:
        rows = rows[:max_rows]
    if not rows:
        raise ValueError("Manifest is empty after applying max_rows")
    if storage not in {"npz", "memmap"}:
        raise ValueError(f"Unknown storage mode: {storage}")
    if resume and storage != "memmap":
        raise ValueError("Resume is supported only with memmap storage")
    if storage == "memmap" and output_npz.suffix != ".npy":
        raise ValueError("Memmap storage requires an .npy output path")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = {
        "auto": "auto",
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[dtype_name]

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    prompts = [
        prompt_from_row(
            tokenizer,
            row,
            prompt_field=prompt_field,
            use_chat_template=use_chat_template,
            messages_field=messages_field,
        )
        for row in rows
    ]
    representations = parse_representation_spec(representation)
    requested_layers = parse_layer_spec(layer_spec)
    manifest_sha256 = sha256_file(manifest_path)
    span_required = any(item in {"claim_final_token", "mean_claim"} for item in representations)
    rendered_spans: Optional[List[Tuple[int, int]]] = None
    if span_required:
        rendered_spans = [
            rendered_char_span(
                rendered_prompt=prompt,
                row=row,
                prompt_field=prompt_field,
                span_start_field=span_start_field,
                span_end_field=span_end_field,
            )
            for prompt, row in zip(prompts, rows)
        ]
    prompt_token_lengths: List[int] = []
    for prompt_batch in batched(prompts, batch_size):
        untruncated = tokenizer(
            list(prompt_batch),
            padding=False,
            truncation=False,
        )
        prompt_token_lengths.extend(len(item) for item in untruncated["input_ids"])
    truncated_indices = [
        index for index, length in enumerate(prompt_token_lengths) if int(length) > int(max_length)
    ]
    if fail_on_truncation and truncated_indices:
        examples = [str(rows[index].get("example_id", index)) for index in truncated_indices[:10]]
        raise ValueError(
            f"{len(truncated_indices)} prompts exceed max_length={max_length}; "
            f"first examples: {examples}"
        )

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    state_path = output_npz.with_suffix(".state.json")
    fingerprint_payload = {
        "manifest_sha256": manifest_sha256,
        "model": model_path,
        "num_rows": len(rows),
        "requested_layers": requested_layers,
        "representations": representations,
        "prompt_field": prompt_field,
        "messages_field": messages_field,
        "max_length": int(max_length),
        "use_chat_template": bool(use_chat_template),
        "dtype": dtype_name,
        "span_start_field": span_start_field if span_required else None,
        "span_end_field": span_end_field if span_required else None,
        "storage_version": "activation_memmap_v1",
    }
    extraction_fingerprint = json_sha256(fingerprint_payload)
    resolved_layers: Optional[List[int]] = None
    completed_rows = 0
    activation_memmap: Optional[np.ndarray] = None
    if storage == "memmap":
        if resume:
            if not state_path.exists() or not output_npz.exists():
                raise ValueError("Resume requested but memmap output/state is missing")
            with state_path.open("r", encoding="utf-8") as handle:
                state = json.load(handle)
            if str(state.get("fingerprint")) != extraction_fingerprint:
                raise ValueError("Activation checkpoint fingerprint mismatch")
            resolved_layers = [int(item) for item in state["resolved_layers"]]
            completed_rows = int(state["completed_rows"])
            activation_memmap = np.load(output_npz, mmap_mode="r+")
            if list(activation_memmap.shape) != [int(item) for item in state["shape"]]:
                raise ValueError("Activation memmap shape does not match checkpoint state")
        elif output_npz.exists() or state_path.exists():
            raise ValueError("Memmap output/state already exists; use --resume or a new path")

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
    )
    model.eval()

    chunks: List[np.ndarray] = []

    with torch.inference_mode():
        batch_starts = list(range(completed_rows, len(prompts), batch_size))
        for start in tqdm(batch_starts, desc="extract"):
            prompt_batch = prompts[start : start + batch_size]
            encoded = tokenizer(
                list(prompt_batch),
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
                return_offsets_mapping=span_required,
            )
            offsets = encoded.pop("offset_mapping", None)
            span_mask = None
            if span_required:
                assert rendered_spans is not None
                if offsets is None:
                    raise ValueError("Tokenizer did not return offsets required for claim readouts")
                span_mask = token_span_mask(
                    offsets,
                    encoded["attention_mask"],
                    rendered_spans[start : start + len(prompt_batch)],
                )
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            if span_mask is not None:
                span_mask = span_mask.to(model.device)
            outputs = model(**encoded, output_hidden_states=True, use_cache=False)
            hidden_states = outputs.hidden_states
            if resolved_layers is None:
                resolved_layers = normalize_layers(requested_layers, len(hidden_states))
            elif resolved_layers != normalize_layers(requested_layers, len(hidden_states)):
                raise ValueError("Resolved layers changed after checkpoint resume")

            vectors_by_representation = []
            for current_representation in representations:
                batch_vectors = []
                for layer in resolved_layers:
                    layer_hidden = hidden_states[layer]
                    vectors = pool_prompt_hidden_states(
                        layer_hidden,
                        encoded["attention_mask"],
                        current_representation,
                        span_mask=span_mask,
                    )
                    batch_vectors.append(vectors.detach().to(torch.float32).cpu().numpy())
                vectors_by_representation.append(np.stack(batch_vectors, axis=1))
            batch_array = np.stack(vectors_by_representation, axis=1).astype(np.float16)
            stored_batch = batch_array[:, 0, :, :] if len(representations) == 1 else batch_array
            if storage == "memmap":
                if activation_memmap is None:
                    shape = (len(rows),) + tuple(stored_batch.shape[1:])
                    activation_memmap = np.lib.format.open_memmap(
                        output_npz,
                        mode="w+",
                        dtype=np.float16,
                        shape=shape,
                    )
                stop = start + len(stored_batch)
                activation_memmap[start:stop] = stored_batch
                activation_memmap.flush()
                completed_rows = stop
                write_json_atomic(
                    {
                        "fingerprint": extraction_fingerprint,
                        "fingerprint_payload": fingerprint_payload,
                        "output": str(output_npz),
                        "shape": list(activation_memmap.shape),
                        "resolved_layers": resolved_layers,
                        "completed_rows": int(completed_rows),
                        "complete": bool(completed_rows == len(rows)),
                    },
                    state_path,
                )
            else:
                chunks.append(stored_batch)

    if resolved_layers is None:
        raise ValueError("No batches were processed")
    if storage == "memmap":
        if activation_memmap is None or completed_rows != len(rows):
            raise ValueError("Memmap extraction ended before all rows were written")
        activations = activation_memmap
    else:
        activations = np.concatenate(chunks, axis=0)
        np.savez_compressed(
            output_npz,
            activations=activations,
            layers=np.array(resolved_layers, dtype=np.int32),
            requested_layers=np.array(requested_layers, dtype=np.int32),
            representations=np.asarray(representations),
        )

    metadata_path = (
        manifest_path
        if reuse_manifest_metadata
        else metadata_output or output_npz.with_suffix(".metadata.jsonl")
    )
    if not reuse_manifest_metadata:
        write_jsonl(rows, metadata_path)

    summary = {
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "model": model_path,
        "output_npz": str(output_npz),
        "metadata_output": str(metadata_path),
        "num_rows": len(rows),
        "activation_shape": list(activations.shape),
        "storage": storage,
        "state_output": str(state_path) if storage == "memmap" else None,
        "extraction_fingerprint": extraction_fingerprint,
        "requested_layers": requested_layers,
        "resolved_layers": resolved_layers,
        "prompt_field": prompt_field,
        "batch_size": batch_size,
        "max_length": max_length,
        "use_chat_template": use_chat_template,
        "dtype": dtype_name,
        "representation": representation,
        "representations": representations,
        "activation_layout": (
            "rows,layers,hidden"
            if len(representations) == 1
            else "rows,representations,layers,hidden"
        ),
        "span_start_field": span_start_field if span_required else None,
        "span_end_field": span_end_field if span_required else None,
        "messages_field": messages_field,
        "fail_on_truncation": bool(fail_on_truncation),
        "max_observed_prompt_tokens": int(max(prompt_token_lengths)),
        "truncated_row_count": int(len(truncated_indices)),
        "truncated_example_ids": [
            str(rows[index].get("example_id", index)) for index in truncated_indices[:100]
        ],
        "reuse_manifest_metadata": bool(reuse_manifest_metadata),
    }
    summary_path = output_npz.with_suffix(".summary.json")
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    summary["summary_output"] = str(summary_path)
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata-output")
    parser.add_argument("--layers", default="0,8,16,-1")
    parser.add_argument("--prompt-field", default="prompt")
    parser.add_argument("--messages-field")
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="bfloat16",
    )
    parser.add_argument(
        "--representation",
        default="last_prompt_token",
        help=(
            "Comma-separated prompt representations: last_prompt_token, mean_prompt, "
            "claim_final_token, mean_claim. Multiple readouts share one forward pass."
        ),
    )
    parser.add_argument("--span-start-field", default="claim_char_start")
    parser.add_argument("--span-end-field", default="claim_char_end")
    parser.add_argument(
        "--storage",
        choices=["npz", "memmap"],
        default="npz",
        help="Use resumable .npy memmap storage for large multi-readout extractions.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--reuse-manifest-metadata",
        action="store_true",
        help="Reference the manifest as aligned metadata instead of writing a duplicate JSONL.",
    )
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument(
        "--fail-on-truncation",
        action="store_true",
        help="Fail before model loading if any rendered prompt exceeds --max-length.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    summary = extract_activations(
        manifest_path=Path(args.manifest),
        model_path=args.model,
        output_npz=Path(args.output),
        metadata_output=Path(args.metadata_output) if args.metadata_output else None,
        layer_spec=args.layers,
        prompt_field=args.prompt_field,
        max_rows=args.max_rows,
        batch_size=args.batch_size,
        max_length=args.max_length,
        use_chat_template=not args.no_chat_template,
        dtype_name=args.dtype,
        representation=args.representation,
        messages_field=args.messages_field,
        fail_on_truncation=args.fail_on_truncation,
        span_start_field=args.span_start_field,
        span_end_field=args.span_end_field,
        storage=args.storage,
        resume=args.resume,
        reuse_manifest_metadata=args.reuse_manifest_metadata,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
