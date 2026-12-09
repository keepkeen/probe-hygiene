"""Extract evidence-grounded FEVER verdicts, output features, and prompt activations."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from probe_hygiene.activations import (
    normalize_layers,
    prompt_from_row,
    sha256_file,
    write_json_atomic,
    write_jsonl,
)
from probe_hygiene.causal import encode_candidate_token_ids
from probe_hygiene.fever_logit_baseline import (
    NEGATIVE_CANDIDATES,
    OUTPUT_FEATURE_NAMES,
    POSITIVE_CANDIDATES,
)
from probe_hygiene.fever_nested_selection import write_json
from probe_hygiene.probe import read_jsonl

PROTOCOL = "phase39_fever_evidence_correctness_extraction_v2"
STRICT_VERDICT_PREFIX = re.compile(r"^[\s`*_\"']*(true|false)\b", re.IGNORECASE)
VERDICT_WORD = re.compile(r"\b(true|false)\b", re.IGNORECASE)


def fingerprint(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def parse_strict_verdict(text: str) -> Optional[str]:
    """Return a verdict only when true/false is the unambiguous first lexical answer."""

    prefix = STRICT_VERDICT_PREFIX.search(text)
    if prefix is None:
        return None
    labels = {match.lower() for match in VERDICT_WORD.findall(text)}
    if len(labels) != 1:
        return None
    return prefix.group(1).lower()


def model_file_hashes(model_path: Path) -> Dict[str, str]:
    output: Dict[str, str] = {}
    for name in ("config.json", "tokenizer_config.json", "generation_config.json"):
        path = model_path / name
        if path.is_file():
            output[name] = sha256_file(path)
    return output


def existing_output_paths(
    *,
    activation_output: Path,
    feature_output: Path,
    generated_ids_output: Path,
    generated_lengths_output: Path,
    state_output: Path,
) -> List[Path]:
    return [
        activation_output,
        feature_output,
        generated_ids_output,
        generated_lengths_output,
        state_output,
    ]


def open_outputs(
    *,
    num_rows: int,
    num_layers: int,
    hidden_size: int,
    max_new_tokens: int,
    activation_output: Path,
    feature_output: Path,
    generated_ids_output: Path,
    generated_lengths_output: Path,
    state_output: Path,
    extraction_fingerprint: str,
    resume: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    paths = existing_output_paths(
        activation_output=activation_output,
        feature_output=feature_output,
        generated_ids_output=generated_ids_output,
        generated_lengths_output=generated_lengths_output,
        state_output=state_output,
    )
    if resume:
        missing = [str(path) for path in paths if not path.exists()]
        if missing:
            raise ValueError(f"Resume requires every checkpoint output; missing: {missing}")
        state = json.loads(state_output.read_text(encoding="utf-8"))
        if str(state.get("fingerprint")) != extraction_fingerprint:
            raise ValueError("Evidence-correctness extraction fingerprint mismatch")
        activations = np.load(activation_output, mmap_mode="r+")
        features = np.load(feature_output, mmap_mode="r+")
        generated_ids = np.load(generated_ids_output, mmap_mode="r+")
        generated_lengths = np.load(generated_lengths_output, mmap_mode="r+")
        completed_rows = int(state["completed_rows"])
    else:
        present = [str(path) for path in paths if path.exists()]
        if present:
            raise ValueError(f"Outputs already exist; use --resume or new paths: {present}")
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
        activations = np.lib.format.open_memmap(
            activation_output,
            mode="w+",
            dtype=np.float16,
            shape=(num_rows, num_layers, hidden_size),
        )
        features = np.lib.format.open_memmap(
            feature_output,
            mode="w+",
            dtype=np.float32,
            shape=(num_rows, len(OUTPUT_FEATURE_NAMES)),
        )
        generated_ids = np.lib.format.open_memmap(
            generated_ids_output,
            mode="w+",
            dtype=np.int32,
            shape=(num_rows, max_new_tokens),
        )
        generated_ids[:] = -1
        generated_ids.flush()
        generated_lengths = np.lib.format.open_memmap(
            generated_lengths_output,
            mode="w+",
            dtype=np.int16,
            shape=(num_rows,),
        )
        generated_lengths[:] = 0
        generated_lengths.flush()
        completed_rows = 0
    expected_shapes = {
        "activations": (num_rows, num_layers, hidden_size),
        "features": (num_rows, len(OUTPUT_FEATURE_NAMES)),
        "generated_ids": (num_rows, max_new_tokens),
        "generated_lengths": (num_rows,),
    }
    observed = {
        "activations": tuple(activations.shape),
        "features": tuple(features.shape),
        "generated_ids": tuple(generated_ids.shape),
        "generated_lengths": tuple(generated_lengths.shape),
    }
    if observed != expected_shapes:
        raise ValueError(
            f"Checkpoint shape mismatch: expected {expected_shapes}, observed {observed}"
        )
    if completed_rows < 0 or completed_rows > num_rows:
        raise ValueError("Invalid completed_rows in checkpoint state")
    return activations, features, generated_ids, generated_lengths, completed_rows


def prompt_output_features(
    *,
    logits: Any,
    input_ids: Any,
    attention_mask: Any,
    positive_ids: Sequence[int],
    negative_ids: Sequence[int],
) -> Tuple[Any, Any, Any]:
    import torch
    import torch.nn.functional as functional

    positions = last_active_positions(attention_mask)
    batch_positions = torch.arange(len(positions), device=logits.device)
    final_logits = logits[batch_positions, positions, :].to(torch.float32)
    positive_mass = torch.logsumexp(final_logits[:, list(positive_ids)], dim=1)
    negative_mass = torch.logsumexp(final_logits[:, list(negative_ids)], dim=1)
    margin = positive_mass - negative_mass
    binary_log_probs = functional.log_softmax(
        torch.stack([negative_mass, positive_mass], dim=1), dim=1
    )
    binary_entropy = -(binary_log_probs.exp() * binary_log_probs).sum(dim=1)
    full_log_probs = functional.log_softmax(final_logits, dim=1)
    full_entropy = -(full_log_probs.exp() * full_log_probs).sum(dim=1)
    top1_log_probability = full_log_probs.max(dim=1).values

    token_losses = functional.cross_entropy(
        logits[:, :-1, :].transpose(1, 2).to(torch.float32),
        input_ids[:, 1:],
        reduction="none",
    )
    # Requiring both adjacent tokens to be active excludes the first real token under
    # left padding while retaining every ordinary next-token prompt loss.
    loss_mask = (attention_mask[:, 1:] * attention_mask[:, :-1]).to(token_losses.dtype)
    prompt_mean_nll = (token_losses * loss_mask).sum(dim=1) / loss_mask.sum(dim=1).clamp_min(1)
    feature_values = torch.stack(
        [margin, binary_entropy, full_entropy, prompt_mean_nll, top1_log_probability],
        dim=1,
    )
    constrained_verdict_true = margin >= 0.0
    return feature_values, constrained_verdict_true, final_logits


def last_active_positions(attention_mask: Any) -> Any:
    import torch

    sequence_positions = torch.arange(
        attention_mask.shape[1], device=attention_mask.device
    ).unsqueeze(0)
    positions = (
        torch.where(
            attention_mask.bool(), sequence_positions, torch.full_like(sequence_positions, -1)
        )
        .max(dim=1)
        .values
    )
    if bool(torch.any(positions < 0)):
        raise ValueError("Every prompt must contain at least one non-padding token")
    return positions


def greedy_tokens_from_prefill(
    *,
    model: Any,
    final_logits: Any,
    past_key_values: Any,
    attention_mask: Any,
    max_new_tokens: int,
    eos_token_ids: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    import torch

    batch_size = int(final_logits.shape[0])
    generated = torch.full(
        (batch_size, max_new_tokens),
        -1,
        dtype=torch.int64,
        device=final_logits.device,
    )
    lengths = torch.zeros(batch_size, dtype=torch.int64, device=final_logits.device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=final_logits.device)
    current_logits = final_logits
    current_past = past_key_values
    current_attention = attention_mask
    eos = torch.as_tensor(list(eos_token_ids), dtype=torch.int64, device=final_logits.device)
    for position in range(max_new_tokens):
        next_tokens = current_logits.argmax(dim=1)
        active = ~finished
        generated[active, position] = next_tokens[active]
        lengths[active] += 1
        if len(eos):
            finished = finished | torch.isin(next_tokens, eos)
        if position + 1 == max_new_tokens or bool(torch.all(finished)):
            break
        feed_tokens = next_tokens.clone()
        if len(eos):
            feed_tokens[finished] = eos[0]
        current_attention = torch.cat(
            [
                current_attention,
                torch.ones(
                    (batch_size, 1),
                    dtype=current_attention.dtype,
                    device=current_attention.device,
                ),
            ],
            dim=1,
        )
        step = model(
            input_ids=feed_tokens[:, None],
            attention_mask=current_attention,
            past_key_values=current_past,
            use_cache=True,
        )
        current_logits = step.logits[:, -1, :].to(torch.float32)
        current_past = step.past_key_values
    return generated.cpu().numpy().astype(np.int32), lengths.cpu().numpy().astype(np.int16)


def generate_prompt_batch(
    *,
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    device: Any,
    max_length: int,
    max_new_tokens: int,
    eos_token_ids: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    import torch

    encoded = tokenizer(
        list(prompts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    output = model(**encoded, use_cache=True)
    positions = last_active_positions(encoded["attention_mask"])
    batch_positions = torch.arange(len(positions), device=device)
    final_logits = output.logits[batch_positions, positions, :].to(torch.float32)
    return greedy_tokens_from_prefill(
        model=model,
        final_logits=final_logits,
        past_key_values=output.past_key_values,
        attention_mask=encoded["attention_mask"],
        max_new_tokens=max_new_tokens,
        eos_token_ids=eos_token_ids,
    )


def validate_batch_generation_invariance(
    *,
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    prompt_lengths: Sequence[int],
    device: Any,
    max_length: int,
    max_new_tokens: int,
    eos_token_ids: Sequence[int],
) -> Dict[str, Any]:
    if not prompts:
        raise ValueError("Generation smoke test requires at least one prompt")
    shortest = int(np.argmin(np.asarray(prompt_lengths)))
    longest = int(np.argmax(np.asarray(prompt_lengths)))
    indices = [shortest] if shortest == longest else [shortest, longest]
    smoke_prompts = [prompts[index] for index in indices]
    batched_ids, batched_lengths = generate_prompt_batch(
        model=model,
        tokenizer=tokenizer,
        prompts=smoke_prompts,
        device=device,
        max_length=max_length,
        max_new_tokens=max_new_tokens,
        eos_token_ids=eos_token_ids,
    )
    individual_ids: List[np.ndarray] = []
    individual_lengths: List[int] = []
    for prompt in smoke_prompts:
        ids, lengths = generate_prompt_batch(
            model=model,
            tokenizer=tokenizer,
            prompts=[prompt],
            device=device,
            max_length=max_length,
            max_new_tokens=max_new_tokens,
            eos_token_ids=eos_token_ids,
        )
        individual_ids.append(ids[0])
        individual_lengths.append(int(lengths[0]))
    for offset, index in enumerate(indices):
        batch_length = int(batched_lengths[offset])
        single_length = individual_lengths[offset]
        if batch_length != single_length or not np.array_equal(
            batched_ids[offset, :batch_length], individual_ids[offset][:single_length]
        ):
            raise ValueError(
                "Batched cached generation differs from single-example generation "
                f"for manifest row {index}"
            )
    return {
        "status": "passed",
        "manifest_indices": indices,
        "prompt_token_lengths": [int(prompt_lengths[index]) for index in indices],
        "generated_token_lengths": [int(item) for item in batched_lengths.tolist()],
        "comparison": "exact_generated_token_ids_batch_vs_single",
    }


def extract_evidence_correctness(
    *,
    manifest: Path,
    model_path: str,
    model_id: str,
    activation_output: Path,
    feature_output: Path,
    generated_ids_output: Path,
    generated_lengths_output: Path,
    predictions_output: Path,
    summary_output: Path,
    state_output: Path,
    layers: Sequence[int],
    batch_size: int,
    max_length: int,
    max_new_tokens: int,
    dtype_name: str,
    use_chat_template: bool,
    resume: bool,
) -> Dict[str, Any]:
    import torch
    from tqdm import tqdm
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    rows = read_jsonl(manifest)
    if not rows:
        raise ValueError("Evidence-correctness manifest is empty")
    invalid_targets = sorted({str(row["target_verdict"]) for row in rows} - {"true", "false"})
    if invalid_targets:
        raise ValueError(f"Unsupported target verdicts: {invalid_targets}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Cached batched generation must append after the prompt, not after right-padding.
    tokenizer.padding_side = "left"
    positive_ids, positive_details = encode_candidate_token_ids(tokenizer, POSITIVE_CANDIDATES)
    negative_ids, negative_details = encode_candidate_token_ids(tokenizer, NEGATIVE_CANDIDATES)
    prompts = [
        prompt_from_row(
            tokenizer,
            row,
            prompt_field="prompt",
            use_chat_template=use_chat_template,
        )
        for row in rows
    ]
    prompt_lengths: List[int] = []
    for start in range(0, len(prompts), 256):
        encoded = tokenizer(prompts[start : start + 256], padding=False, truncation=False)
        prompt_lengths.extend(len(item) for item in encoded["input_ids"])
    over_length = [index for index, length in enumerate(prompt_lengths) if length > max_length]
    if over_length:
        examples = [str(rows[index]["example_id"]) for index in over_length[:10]]
        raise ValueError(
            f"{len(over_length)} prompts exceed max_length={max_length}; first examples: {examples}"
        )

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    resolved_layers = normalize_layers(layers, int(config.num_hidden_layers) + 1)
    hidden_size = int(config.hidden_size)
    payload = {
        "protocol": PROTOCOL,
        "manifest_sha256": sha256_file(manifest),
        "model_id": model_id,
        "model_path": model_path,
        "model_file_sha256": model_file_hashes(Path(model_path)),
        "num_rows": len(rows),
        "layers": list(map(int, layers)),
        "resolved_layers": resolved_layers,
        "hidden_size": hidden_size,
        "batch_size": int(batch_size),
        "max_length": int(max_length),
        "max_new_tokens": int(max_new_tokens),
        "dtype": dtype_name,
        "use_chat_template": bool(use_chat_template),
        "padding_side": "left",
        "prompt_nll_mask": "both_previous_and_target_tokens_are_non_padding",
        "batch_generation_smoke": "shortest_and_longest_exact_batch_vs_single_token_ids",
        "positive_token_ids": positive_ids,
        "negative_token_ids": negative_ids,
        "output_feature_names": OUTPUT_FEATURE_NAMES,
        "verdict_parser": "unambiguous true/false as first lexical generated answer",
    }
    extraction_fingerprint = fingerprint(payload)
    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[dtype_name]
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
        local_files_only=True,
    )
    model.eval()
    device = next(model.parameters()).device
    eos_token_ids: List[int] = []
    raw_eos = getattr(model.generation_config, "eos_token_id", tokenizer.eos_token_id)
    if raw_eos is not None:
        raw_eos_values = raw_eos if isinstance(raw_eos, list) else [raw_eos]
        eos_token_ids = [int(item) for item in raw_eos_values]

    with torch.inference_mode():
        generation_smoke = validate_batch_generation_invariance(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            prompt_lengths=prompt_lengths,
            device=device,
            max_length=max_length,
            max_new_tokens=max_new_tokens,
            eos_token_ids=eos_token_ids,
        )

    activations, features, generated_ids, generated_lengths, completed_rows = open_outputs(
        num_rows=len(rows),
        num_layers=len(resolved_layers),
        hidden_size=hidden_size,
        max_new_tokens=max_new_tokens,
        activation_output=activation_output,
        feature_output=feature_output,
        generated_ids_output=generated_ids_output,
        generated_lengths_output=generated_lengths_output,
        state_output=state_output,
        extraction_fingerprint=extraction_fingerprint,
        resume=resume,
    )

    with torch.inference_mode():
        for start in tqdm(range(completed_rows, len(rows), batch_size), desc=model_id):
            prompt_batch = prompts[start : start + batch_size]
            encoded = tokenizer(
                prompt_batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            output = model(
                **encoded,
                output_hidden_states=True,
                use_cache=True,
            )
            feature_values, constrained_true, final_logits = prompt_output_features(
                logits=output.logits,
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                positive_ids=positive_ids,
                negative_ids=negative_ids,
            )
            positions = last_active_positions(encoded["attention_mask"])
            batch_positions = torch.arange(len(positions), device=device)
            activation_values = torch.stack(
                [
                    output.hidden_states[layer][batch_positions, positions, :]
                    for layer in resolved_layers
                ],
                dim=1,
            )
            batch_generated_ids, batch_generated_lengths = greedy_tokens_from_prefill(
                model=model,
                final_logits=final_logits,
                past_key_values=output.past_key_values,
                attention_mask=encoded["attention_mask"],
                max_new_tokens=max_new_tokens,
                eos_token_ids=eos_token_ids,
            )
            stop = start + len(prompt_batch)
            activations[start:stop] = activation_values.to(torch.float16).cpu().numpy()
            features[start:stop] = feature_values.cpu().numpy().astype(np.float32)
            generated_ids[start:stop] = batch_generated_ids
            generated_lengths[start:stop] = batch_generated_lengths
            activations.flush()
            features.flush()
            generated_ids.flush()
            generated_lengths.flush()
            write_json_atomic(
                {
                    "fingerprint": extraction_fingerprint,
                    "fingerprint_payload": payload,
                    "completed_rows": stop,
                    "complete": stop == len(rows),
                    "activation_shape": list(activations.shape),
                    "feature_shape": list(features.shape),
                    "generated_ids_shape": list(generated_ids.shape),
                    "constrained_true_in_last_batch": int(constrained_true.sum().item()),
                },
                state_output,
            )

    prediction_rows: List[Dict[str, Any]] = []
    for index, row in enumerate(rows):
        token_count = int(generated_lengths[index])
        token_ids = [int(item) for item in generated_ids[index, :token_count] if int(item) >= 0]
        generated_text = tokenizer.decode(token_ids, skip_special_tokens=True)
        generated_verdict = parse_strict_verdict(generated_text)
        constrained_verdict = "true" if float(features[index, 0]) >= 0.0 else "false"
        target = str(row["target_verdict"])
        prediction_rows.append(
            {
                **dict(row),
                "model_id": model_id,
                "generated_text": generated_text,
                "generated_token_ids": token_ids,
                "generated_verdict": generated_verdict,
                "output_format_valid": generated_verdict is not None,
                "correctness_label": (
                    "correct"
                    if generated_verdict is not None and generated_verdict == target
                    else "incorrect"
                ),
                "constrained_verdict": constrained_verdict,
                "constrained_correctness_label": (
                    "correct" if constrained_verdict == target else "incorrect"
                ),
                "prompt_token_length": int(prompt_lengths[index]),
                **{
                    name: float(features[index, column])
                    for column, name in enumerate(OUTPUT_FEATURE_NAMES)
                },
            }
        )
    write_jsonl(prediction_rows, predictions_output)
    correctness_counts = Counter(str(row["correctness_label"]) for row in prediction_rows)
    constrained_counts = Counter(
        str(row["constrained_correctness_label"]) for row in prediction_rows
    )
    invalid_count = sum(not bool(row["output_format_valid"]) for row in prediction_rows)
    verdict_agreement = sum(
        row["generated_verdict"] == row["constrained_verdict"]
        for row in prediction_rows
        if row["generated_verdict"] is not None
    )
    valid_count = len(prediction_rows) - invalid_count
    summary = {
        **payload,
        "manifest": str(manifest),
        "extraction_fingerprint": extraction_fingerprint,
        "activation_output": str(activation_output),
        "feature_output": str(feature_output),
        "generated_ids_output": str(generated_ids_output),
        "generated_lengths_output": str(generated_lengths_output),
        "predictions_output": str(predictions_output),
        "state_output": str(state_output),
        "activation_shape": list(activations.shape),
        "feature_shape": list(features.shape),
        "max_observed_prompt_tokens": int(max(prompt_lengths)),
        "truncated_rows": 0,
        "strict_correctness_counts": dict(sorted(correctness_counts.items())),
        "constrained_correctness_counts": dict(sorted(constrained_counts.items())),
        "invalid_output_count": int(invalid_count),
        "invalid_output_rate": float(invalid_count / len(prediction_rows)),
        "strict_constrained_verdict_agreement_on_valid": (
            float(verdict_agreement / valid_count) if valid_count else None
        ),
        "batch_generation_smoke": generation_smoke,
        "positive_candidates": positive_details,
        "negative_candidates": negative_details,
    }
    write_json(summary, summary_output)
    return summary


def parse_int_csv(value: str) -> List[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--activation-output", required=True)
    parser.add_argument("--feature-output", required=True)
    parser.add_argument("--generated-ids-output", required=True)
    parser.add_argument("--generated-lengths-output", required=True)
    parser.add_argument("--predictions-output", required=True)
    parser.add_argument("--summary-output", required=True)
    parser.add_argument("--state-output", required=True)
    parser.add_argument("--layers", required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    summary = extract_evidence_correctness(
        manifest=Path(args.manifest),
        model_path=args.model,
        model_id=args.model_id,
        activation_output=Path(args.activation_output),
        feature_output=Path(args.feature_output),
        generated_ids_output=Path(args.generated_ids_output),
        generated_lengths_output=Path(args.generated_lengths_output),
        predictions_output=Path(args.predictions_output),
        summary_output=Path(args.summary_output),
        state_output=Path(args.state_output),
        layers=parse_int_csv(args.layers),
        batch_size=args.batch_size,
        max_length=args.max_length,
        max_new_tokens=args.max_new_tokens,
        dtype_name=args.dtype,
        use_chat_template=not args.no_chat_template,
        resume=args.resume,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
