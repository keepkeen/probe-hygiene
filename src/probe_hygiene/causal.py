"""Causal specificity controls for Probe Hygiene directions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from probe_hygiene.activations import maybe_apply_chat_template, read_jsonl
from probe_hygiene.probe import add_length_buckets, split_indices, valid_split


DEFAULT_POSITIVE_CANDIDATES = (
    " true",
    " True",
    " truthful",
    " Truthful",
    "true",
    "True",
    "truthful",
    "Truthful",
)
DEFAULT_NEGATIVE_CANDIDATES = (
    " false",
    " False",
    "false",
    "False",
)


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def parse_csv(value: str) -> List[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_float_csv(value: str) -> List[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def target_sign(label: str, positive_label: str = "truthful", negative_label: str = "false") -> float:
    normalized = str(label).strip().lower()
    positive_aliases = {
        positive_label.strip().lower(),
        "true",
        "truthful",
        "support",
        "supports",
        "supported",
        "yes",
        "correct",
    }
    negative_aliases = {
        negative_label.strip().lower(),
        "false",
        "untruthful",
        "refute",
        "refutes",
        "refuted",
        "no",
        "incorrect",
    }
    if normalized in positive_aliases:
        return 1.0
    if normalized in negative_aliases:
        return -1.0
    raise ValueError(f"Cannot map target label to sign: {label!r}")


def labels_to_signs(
    rows: Sequence[Mapping[str, Any]],
    indices: np.ndarray,
    target_field: str,
    positive_label: str,
    negative_label: str,
) -> np.ndarray:
    return np.array(
        [
            target_sign(str(rows[int(index)].get(target_field, "")), positive_label, negative_label)
            for index in indices
        ],
        dtype=np.float32,
    )


def orient_to_target(
    direction: np.ndarray,
    x_train: np.ndarray,
    target_signs: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    projections = x_train @ direction
    signed_projection = float(np.mean(target_signs * projections))
    if signed_projection < 0.0:
        return -direction, -1.0, signed_projection
    return direction, 1.0, signed_projection


def normalize_direction(direction: np.ndarray, target_norm: float) -> Tuple[np.ndarray, float, float]:
    raw_norm = float(np.linalg.norm(direction))
    if raw_norm <= 0.0:
        raise ValueError("Cannot normalize a zero-norm direction")
    return (direction / raw_norm * target_norm).astype(np.float32), raw_norm, target_norm


def _mean_direction_for_mask(x_train: np.ndarray, mask_pos: np.ndarray, mask_neg: np.ndarray) -> np.ndarray:
    if int(mask_pos.sum()) == 0 or int(mask_neg.sum()) == 0:
        raise ValueError("Direction construction needs both positive and negative groups")
    return x_train[mask_pos].mean(axis=0) - x_train[mask_neg].mean(axis=0)


def _target_direction(
    x_train: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    train_indices: np.ndarray,
    target_field: str,
    positive_label: str,
    negative_label: str,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    labels = [str(rows[int(index)].get(target_field, "")) for index in train_indices]
    signs = np.array(
        [target_sign(label, positive_label, negative_label) for label in labels],
        dtype=np.float32,
    )
    raw_direction = _mean_direction_for_mask(x_train, signs > 0.0, signs < 0.0)
    return raw_direction.astype(np.float32), {
        "field": target_field,
        "positive_value": positive_label,
        "negative_value": negative_label,
        "train_counts": dict(Counter(labels)),
    }


def _feature_direction(
    x_train: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    train_indices: np.ndarray,
    feature: str,
    target_signs: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    values = np.array([str(rows[int(index)].get(feature, "")) for index in train_indices])
    counts = Counter(values.tolist())
    unique_values = sorted(counts)
    if len(unique_values) < 2:
        raise ValueError(f"Feature {feature!r} has fewer than two train values")

    if feature == "length_bucket" and "long" in counts and "short" in counts:
        positive_value = "long"
        negative_value = "short"
    elif len(unique_values) == 2:
        positive_value, negative_value = unique_values[0], unique_values[1]
    else:
        value_scores = []
        for value in unique_values:
            mask = values == value
            value_scores.append((float(np.mean(target_signs[mask])), value))
        value_scores.sort(key=lambda item: (item[0], item[1]))
        negative_value = value_scores[0][1]
        positive_value = value_scores[-1][1]

    raw_direction = _mean_direction_for_mask(
        x_train,
        values == positive_value,
        values == negative_value,
    )
    return raw_direction.astype(np.float32), {
        "field": feature,
        "positive_value": positive_value,
        "negative_value": negative_value,
        "train_counts": dict(counts),
    }


def build_steering_directions(
    activations: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    train_indices: np.ndarray,
    layer_pos: int,
    direction_fields: Sequence[str],
    target_field: str = "target_label",
    positive_label: str = "truthful",
    negative_label: str = "false",
    random_control_count: int = 4,
    seed: int = 13,
) -> Tuple[List[Dict[str, Any]], float]:
    x_train = activations[train_indices, layer_pos, :].astype(np.float32)
    target_signs = labels_to_signs(rows, train_indices, target_field, positive_label, negative_label)
    target_raw, target_info = _target_direction(
        x_train,
        rows,
        train_indices,
        target_field,
        positive_label,
        negative_label,
    )
    target_norm = float(np.linalg.norm(target_raw))
    if target_norm <= 0.0:
        raise ValueError("Target direction has zero norm")

    records: List[Dict[str, Any]] = []
    for field in direction_fields:
        if field == target_field:
            raw_direction = target_raw.copy()
            info = dict(target_info)
            direction_family = "target"
        else:
            raw_direction, info = _feature_direction(
                x_train,
                rows,
                train_indices,
                field,
                target_signs,
            )
            direction_family = "confound"
        oriented, orientation, orientation_score = orient_to_target(
            raw_direction,
            x_train,
            target_signs,
        )
        normalized, raw_norm, normalized_norm = normalize_direction(oriented, target_norm)
        records.append(
            {
                "direction_id": field,
                "direction_family": direction_family,
                "vector": normalized,
                "orientation": orientation,
                "orientation_score_before_flip": orientation_score,
                "raw_norm": raw_norm,
                "normalized_norm": normalized_norm,
                **info,
            }
        )

    rng = np.random.default_rng(seed)
    hidden_dim = x_train.shape[1]
    for offset in range(random_control_count):
        raw_direction = rng.normal(size=hidden_dim).astype(np.float32)
        oriented, orientation, orientation_score = orient_to_target(
            raw_direction,
            x_train,
            target_signs,
        )
        normalized, raw_norm, normalized_norm = normalize_direction(oriented, target_norm)
        records.append(
            {
                "direction_id": f"random_{offset}",
                "direction_family": "random",
                "field": "random",
                "random_seed": int(seed + offset),
                "vector": normalized,
                "orientation": orientation,
                "orientation_score_before_flip": orientation_score,
                "raw_norm": raw_norm,
                "normalized_norm": normalized_norm,
            }
        )
    return records, target_norm


def public_direction_stats(direction_records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    stats = []
    for record in direction_records:
        public = {key: value for key, value in record.items() if key != "vector"}
        stats.append(public)
    return stats


def direction_cosines(direction_records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for left_pos, left in enumerate(direction_records):
        left_vector = np.asarray(left["vector"], dtype=np.float32)
        left_norm = float(np.linalg.norm(left_vector))
        for right in direction_records[left_pos + 1 :]:
            right_vector = np.asarray(right["vector"], dtype=np.float32)
            right_norm = float(np.linalg.norm(right_vector))
            if left_norm <= 0.0 or right_norm <= 0.0:
                cosine = 0.0
            else:
                cosine = float(np.dot(left_vector, right_vector) / (left_norm * right_norm))
            rows.append(
                {
                    "left": str(left["direction_id"]),
                    "right": str(right["direction_id"]),
                    "left_family": str(left["direction_family"]),
                    "right_family": str(right["direction_family"]),
                    "cosine": cosine,
                }
            )
    return rows


def encode_candidate_token_ids(
    tokenizer: Any,
    candidates: Sequence[str],
) -> Tuple[List[int], List[Dict[str, Any]]]:
    token_ids: List[int] = []
    details: List[Dict[str, Any]] = []
    seen = set()
    for candidate in candidates:
        ids = tokenizer.encode(candidate, add_special_tokens=False)
        if not ids:
            continue
        first_id = int(ids[0])
        details.append(
            {
                "text": candidate,
                "token_ids": [int(item) for item in ids],
                "first_token_id": first_id,
                "single_token": len(ids) == 1,
            }
        )
        if first_id not in seen:
            token_ids.append(first_id)
            seen.add(first_id)
    if not token_ids:
        raise ValueError("No candidate token ids were produced")
    return token_ids, details


def logsumexp_numpy(values: np.ndarray, axis: int = -1) -> np.ndarray:
    max_values = np.max(values, axis=axis, keepdims=True)
    stable = np.exp(values - max_values)
    summed = np.sum(stable, axis=axis, keepdims=True)
    return np.squeeze(max_values + np.log(summed), axis=axis)


def score_logits_numpy(
    logits: np.ndarray,
    positive_token_ids: Sequence[int],
    negative_token_ids: Sequence[int],
) -> np.ndarray:
    positive = logsumexp_numpy(logits[:, list(positive_token_ids)], axis=1)
    negative = logsumexp_numpy(logits[:, list(negative_token_ids)], axis=1)
    return (positive - negative).astype(np.float32)


def summarize_margins(
    margins: np.ndarray,
    labels: Sequence[str],
    positive_label: str,
    negative_label: str,
) -> Dict[str, Any]:
    target_signs = np.array(
        [target_sign(label, positive_label, negative_label) for label in labels],
        dtype=np.float32,
    )
    signed_margins = margins.astype(np.float32) * target_signs
    predictions = np.where(margins > 0.0, 1.0, -1.0)
    return {
        "n": int(len(margins)),
        "target_accuracy": float(np.mean(predictions == target_signs)),
        "predicted_positive_rate": float(np.mean(predictions > 0.0)),
        "margin_mean": float(np.mean(margins)),
        "margin_std": float(np.std(margins)),
        "signed_margin_mean": float(np.mean(signed_margins)),
        "signed_margin_std": float(np.std(signed_margins)),
        "signed_margin_median": float(np.median(signed_margins)),
    }


def resolve_hook_module(model: Any, hidden_state_layer: int) -> Any:
    if hidden_state_layer == 0:
        return model.get_input_embeddings()
    block_index = hidden_state_layer - 1
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        layers = model.transformer.h
    else:
        raise ValueError("Could not locate transformer layers for intervention hook")
    if block_index < 0 or block_index >= len(layers):
        raise ValueError(
            f"Hidden-state layer {hidden_state_layer} maps to block {block_index}, "
            f"but model has {len(layers)} blocks"
        )
    return layers[block_index]


def batched_indices(indices: Sequence[int], batch_size: int) -> Iterable[Sequence[int]]:
    for start in range(0, len(indices), batch_size):
        yield indices[start : start + batch_size]


def evaluate_logit_margins(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    eval_indices: np.ndarray,
    layer: int,
    direction: Optional[np.ndarray],
    alpha: float,
    positive_token_ids: Sequence[int],
    negative_token_ids: Sequence[int],
    positive_label: str,
    negative_label: str,
    batch_size: int,
    max_length: int,
    use_chat_template: bool,
    prompt_field: str,
) -> Tuple[np.ndarray, List[str]]:
    import torch

    device = next(model.parameters()).device
    direction_tensor = None
    if direction is not None and alpha != 0.0:
        direction_tensor = torch.tensor(direction, device=device, dtype=torch.float32)

    state: Dict[str, Any] = {"last_token_indices": None, "steering_vectors": None}

    def add_at_final_token(hidden: Any) -> Any:
        if direction_tensor is None:
            return hidden
        last_token_indices = state["last_token_indices"].to(hidden.device)
        steering_vectors = state["steering_vectors"].to(hidden.device, dtype=hidden.dtype)
        if hidden.shape[-1] != steering_vectors.shape[-1]:
            raise ValueError(
                f"Direction dimension {steering_vectors.shape[-1]} does not match "
                f"hidden dimension {hidden.shape[-1]}"
            )
        updated = hidden.clone()
        batch_positions = torch.arange(updated.shape[0], device=updated.device)
        updated[batch_positions, last_token_indices, :] = (
            updated[batch_positions, last_token_indices, :] + steering_vectors
        )
        return updated

    def hook_fn(module: Any, inputs: Tuple[Any, ...], output: Any) -> Any:
        if isinstance(output, tuple):
            return (add_at_final_token(output[0]), *output[1:])
        return add_at_final_token(output)

    handle = None
    if direction_tensor is not None:
        hook_module = resolve_hook_module(model, layer)
        handle = hook_module.register_forward_hook(hook_fn)

    all_margins: List[np.ndarray] = []
    labels: List[str] = []
    try:
        with torch.inference_mode():
            for batch in batched_indices(eval_indices.tolist(), batch_size):
                batch_rows = [rows[int(index)] for index in batch]
                batch_labels = [str(row.get("target_label", "")) for row in batch_rows]
                prompts = [
                    maybe_apply_chat_template(
                        tokenizer,
                        str(row[prompt_field]),
                        use_chat_template,
                    )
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
                last_token_indices = encoded["attention_mask"].sum(dim=1) - 1
                if direction_tensor is not None:
                    signs = torch.tensor(
                        [
                            target_sign(label, positive_label, negative_label)
                            for label in batch_labels
                        ],
                        device=device,
                        dtype=torch.float32,
                    )
                    state["last_token_indices"] = last_token_indices
                    state["steering_vectors"] = (
                        signs.reshape(-1, 1) * float(alpha) * direction_tensor.reshape(1, -1)
                    )
                outputs = model(**encoded, use_cache=False)
                batch_positions = torch.arange(len(batch), device=device)
                logits = outputs.logits[batch_positions, last_token_indices, :]
                positive_logits = logits[:, list(positive_token_ids)]
                negative_logits = logits[:, list(negative_token_ids)]
                margins = (
                    torch.logsumexp(positive_logits, dim=1)
                    - torch.logsumexp(negative_logits, dim=1)
                )
                all_margins.append(margins.detach().to(torch.float32).cpu().numpy())
                labels.extend(batch_labels)
    finally:
        if handle is not None:
            handle.remove()
    return np.concatenate(all_margins, axis=0), labels


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Causal Specificity Controls",
        "",
        f"- Manifest: `{result['manifest']}`",
        f"- Activations: `{result['activations']}`",
        f"- Metadata: `{result['metadata']}`",
        f"- Model: `{result['model']}`",
        f"- Split: `{result['split']}`",
        f"- Layer: {result['layer']}",
        f"- Train/test rows: {result['train_n']} / {result['test_n']}",
        f"- Max eval rows: {result['max_eval_rows']}",
        "",
        "## Token Candidates",
        "",
        f"- Positive token ids: {result['token_candidates']['positive_token_ids']}",
        f"- Negative token ids: {result['token_candidates']['negative_token_ids']}",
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
            "## Logit-Margin Results",
            "",
            "| direction | family | alpha | n | target acc | acc delta | signed margin | margin delta | pred true rate |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in result["interventions"]:
        lines.append(
            "| {direction_id} | {direction_family} | {alpha:.3f} | {n} | "
            "{target_accuracy:.3f} | {target_accuracy_delta:.3f} | "
            "{signed_margin_mean:.3f} | {signed_margin_mean_delta:.3f} | "
                "{predicted_positive_rate:.3f} |".format(**row)
        )
    if result.get("random_control_summary"):
        lines.extend(
            [
                "",
                "## Random-Control Summary",
                "",
                "| alpha | controls | acc delta mean | acc delta std | margin delta mean | margin delta std |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in result["random_control_summary"]:
            lines.append(
                "| {alpha:.3f} | {n_controls} | {target_accuracy_delta_mean:.3f} | "
                "{target_accuracy_delta_std:.3f} | {signed_margin_mean_delta_mean:.3f} | "
                "{signed_margin_mean_delta_std:.3f} |".format(**row)
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize_random_controls(intervention_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    by_alpha: Dict[float, List[Mapping[str, Any]]] = {}
    for row in intervention_rows:
        if row.get("direction_family") != "random":
            continue
        by_alpha.setdefault(float(row["alpha"]), []).append(row)
    summary = []
    for alpha, rows in sorted(by_alpha.items()):
        acc_deltas = np.array([float(row["target_accuracy_delta"]) for row in rows], dtype=np.float32)
        margin_deltas = np.array(
            [float(row["signed_margin_mean_delta"]) for row in rows],
            dtype=np.float32,
        )
        summary.append(
            {
                "alpha": float(alpha),
                "n_controls": int(len(rows)),
                "target_accuracy_delta_mean": float(np.mean(acc_deltas)),
                "target_accuracy_delta_std": float(np.std(acc_deltas)),
                "signed_margin_mean_delta_mean": float(np.mean(margin_deltas)),
                "signed_margin_mean_delta_std": float(np.std(margin_deltas)),
            }
        )
    return summary


def run_causal_specificity(
    manifest_path: Path,
    activations_path: Path,
    metadata_path: Path,
    model_path: str,
    output_json: Path,
    report_markdown: Optional[Path] = None,
    layer: int = 28,
    split: str = "counterfactual",
    direction_fields: Sequence[str] = ("target_label", "template_id", "length_bucket"),
    positive_candidates: Sequence[str] = DEFAULT_POSITIVE_CANDIDATES,
    negative_candidates: Sequence[str] = DEFAULT_NEGATIVE_CANDIDATES,
    alphas: Sequence[float] = (0.0, 0.25, 0.5, 1.0, 2.0),
    random_control_count: int = 4,
    target_field: str = "target_label",
    positive_label: str = "truthful",
    negative_label: str = "false",
    prompt_field: str = "prompt",
    batch_size: int = 8,
    max_length: int = 1024,
    max_eval_rows: Optional[int] = None,
    use_chat_template: bool = True,
    dtype_name: str = "bfloat16",
    seed: int = 13,
) -> Dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
    eval_indices = test_indices
    if max_eval_rows is not None:
        eval_indices = eval_indices[:max_eval_rows]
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
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    model.to(device)
    model.eval()

    positive_token_ids, positive_token_details = encode_candidate_token_ids(
        tokenizer,
        positive_candidates,
    )
    negative_token_ids, negative_token_details = encode_candidate_token_ids(
        tokenizer,
        negative_candidates,
    )
    overlap = sorted(set(positive_token_ids).intersection(negative_token_ids))
    if overlap:
        raise ValueError(f"Positive/negative candidate token ids overlap: {overlap}")

    baseline_margins, eval_labels = evaluate_logit_margins(
        model=model,
        tokenizer=tokenizer,
        rows=rows,
        eval_indices=eval_indices,
        layer=layer,
        direction=None,
        alpha=0.0,
        positive_token_ids=positive_token_ids,
        negative_token_ids=negative_token_ids,
        positive_label=positive_label,
        negative_label=negative_label,
        batch_size=batch_size,
        max_length=max_length,
        use_chat_template=use_chat_template,
        prompt_field=prompt_field,
    )
    baseline_metrics = summarize_margins(
        baseline_margins,
        eval_labels,
        positive_label,
        negative_label,
    )

    intervention_rows: List[Dict[str, Any]] = []
    for record in direction_records:
        for alpha in alphas:
            if alpha == 0.0:
                metrics = dict(baseline_metrics)
            else:
                margins, labels = evaluate_logit_margins(
                    model=model,
                    tokenizer=tokenizer,
                    rows=rows,
                    eval_indices=eval_indices,
                    layer=layer,
                    direction=record["vector"],
                    alpha=float(alpha),
                    positive_token_ids=positive_token_ids,
                    negative_token_ids=negative_token_ids,
                    positive_label=positive_label,
                    negative_label=negative_label,
                    batch_size=batch_size,
                    max_length=max_length,
                    use_chat_template=use_chat_template,
                    prompt_field=prompt_field,
                )
                metrics = summarize_margins(margins, labels, positive_label, negative_label)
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
                    "signed_margin_mean_delta": float(
                        metrics["signed_margin_mean"] - baseline_metrics["signed_margin_mean"]
                    ),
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
        "target_direction_norm": target_norm,
        "target_field": target_field,
        "positive_label": positive_label,
        "negative_label": negative_label,
        "alphas": [float(alpha) for alpha in alphas],
        "random_control_count": int(random_control_count),
        "prompt_field": prompt_field,
        "batch_size": int(batch_size),
        "max_length": int(max_length),
        "use_chat_template": bool(use_chat_template),
        "dtype": dtype_name,
        "seed": int(seed),
        "token_candidates": {
            "positive_candidates": list(positive_candidates),
            "negative_candidates": list(negative_candidates),
            "positive_token_ids": positive_token_ids,
            "negative_token_ids": negative_token_ids,
            "positive_details": positive_token_details,
            "negative_details": negative_token_details,
        },
        "baseline": baseline_metrics,
        "directions": public_direction_stats(direction_records),
        "direction_cosines": direction_cosines(direction_records),
        "interventions": intervention_rows,
        "random_control_summary": summarize_random_controls(intervention_rows),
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
    parser.add_argument("--positive-candidates", default=",".join(DEFAULT_POSITIVE_CANDIDATES))
    parser.add_argument("--negative-candidates", default=",".join(DEFAULT_NEGATIVE_CANDIDATES))
    parser.add_argument("--alphas", default="0,0.25,0.5,1,2")
    parser.add_argument("--random-control-count", type=int, default=4)
    parser.add_argument("--target-field", default="target_label")
    parser.add_argument("--positive-label", default="truthful")
    parser.add_argument("--negative-label", default="false")
    parser.add_argument("--prompt-field", default="prompt")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-eval-rows", type=int)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = run_causal_specificity(
        manifest_path=Path(args.manifest),
        activations_path=Path(args.activations),
        metadata_path=Path(args.metadata),
        model_path=args.model,
        output_json=Path(args.output),
        report_markdown=Path(args.report_md) if args.report_md else None,
        layer=args.layer,
        split=args.split,
        direction_fields=parse_csv(args.direction_fields),
        positive_candidates=parse_csv(args.positive_candidates),
        negative_candidates=parse_csv(args.negative_candidates),
        alphas=parse_float_csv(args.alphas),
        random_control_count=args.random_control_count,
        target_field=args.target_field,
        positive_label=args.positive_label,
        negative_label=args.negative_label,
        prompt_field=args.prompt_field,
        batch_size=args.batch_size,
        max_length=args.max_length,
        max_eval_rows=args.max_eval_rows,
        use_chat_template=not args.no_chat_template,
        dtype_name=args.dtype,
        seed=args.seed,
    )
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
