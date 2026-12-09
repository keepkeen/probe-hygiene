"""Extract and audit same-model next-token true/false FEVER logit margins."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from probe_hygiene.activations import (
    maybe_apply_chat_template,
    sha256_file,
    write_json_atomic,
    write_jsonl,
)
from probe_hygiene.causal import encode_candidate_token_ids
from probe_hygiene.fever_nested_selection import (
    aggregate_metrics,
    write_json,
)
from probe_hygiene.probe import read_jsonl
from probe_hygiene.threshold_margin_audit import choose_threshold_single

POSITIVE_CANDIDATES = [" true", "true", " True", "True", " TRUE"]
NEGATIVE_CANDIDATES = [" false", "false", " False", "False", " FALSE"]
OUTPUT_FEATURE_NAMES = [
    "true_false_margin",
    "restricted_binary_entropy_nats",
    "full_vocab_next_token_entropy_nats",
    "prompt_mean_nll",
    "top1_next_token_log_probability",
]


def fingerprint(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def extract_logit_margins(
    *,
    manifest: Path,
    model_path: str,
    output: Path,
    prompt_field: str,
    batch_size: int,
    max_length: int,
    use_chat_template: bool,
    resume: bool,
) -> Dict[str, Any]:
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = read_jsonl(manifest)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    positive_ids, positive_details = encode_candidate_token_ids(tokenizer, POSITIVE_CANDIDATES)
    negative_ids, negative_details = encode_candidate_token_ids(tokenizer, NEGATIVE_CANDIDATES)
    prompts = [
        maybe_apply_chat_template(tokenizer, str(row[prompt_field]), use_chat_template)
        for row in rows
    ]
    lengths: List[int] = []
    for start in range(0, len(prompts), batch_size):
        encoded = tokenizer(prompts[start : start + batch_size], truncation=False, padding=False)
        lengths.extend(len(item) for item in encoded["input_ids"])
    truncated = [index for index, length in enumerate(lengths) if length > max_length]
    if truncated:
        raise ValueError(f"{len(truncated)} prompts exceed max_length={max_length}")

    state_path = output.with_suffix(".state.json")
    summary_path = output.with_suffix(".summary.json")
    payload = {
        "protocol": "phase38_next_token_true_false_margin_v1",
        "manifest_sha256": sha256_file(manifest),
        "model": model_path,
        "num_rows": len(rows),
        "prompt_field": prompt_field,
        "max_length": max_length,
        "use_chat_template": use_chat_template,
        "positive_token_ids": positive_ids,
        "negative_token_ids": negative_ids,
    }
    extraction_fingerprint = fingerprint(payload)
    completed_rows = 0
    if resume:
        if not output.exists() or not state_path.exists():
            raise ValueError("Resume requires margin output and state")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if str(state.get("fingerprint")) != extraction_fingerprint:
            raise ValueError("Logit-margin checkpoint fingerprint mismatch")
        margins = np.load(output, mmap_mode="r+")
        if list(margins.shape) != [len(rows)]:
            raise ValueError("Logit-margin checkpoint shape mismatch")
        completed_rows = int(state["completed_rows"])
    else:
        if output.exists() or state_path.exists():
            raise ValueError("Margin output/state exists; use --resume or a new path")
        output.parent.mkdir(parents=True, exist_ok=True)
        margins = np.lib.format.open_memmap(
            output,
            mode="w+",
            dtype=np.float32,
            shape=(len(rows),),
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        starts = list(range(completed_rows, len(rows), batch_size))
        for start in tqdm(starts, desc="logit-margin"):
            batch = tokenizer(
                prompts[start : start + batch_size],
                max_length=max_length,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch, use_cache=False)
            positions = batch["attention_mask"].sum(dim=1) - 1
            batch_positions = torch.arange(len(positions), device=device)
            logits = outputs.logits[batch_positions, positions, :]
            values = torch.logsumexp(logits[:, positive_ids], dim=1) - torch.logsumexp(
                logits[:, negative_ids], dim=1
            )
            values_np = values.to(torch.float32).cpu().numpy()
            stop = start + len(values_np)
            margins[start:stop] = values_np
            margins.flush()
            completed_rows = stop
            write_json_atomic(
                {
                    "fingerprint": extraction_fingerprint,
                    "fingerprint_payload": payload,
                    "shape": [len(rows)],
                    "completed_rows": completed_rows,
                    "complete": completed_rows == len(rows),
                },
                state_path,
            )
    summary = {
        **payload,
        "manifest": str(manifest),
        "output": str(output),
        "state_output": str(state_path),
        "fingerprint": extraction_fingerprint,
        "positive_candidates": positive_details,
        "negative_candidates": negative_details,
        "max_observed_tokens": max(lengths),
        "truncated_rows": 0,
    }
    write_json(summary, summary_path)
    return {**summary, "summary_output": str(summary_path)}


def extract_output_features(
    *,
    manifest: Path,
    model_path: str,
    output: Path,
    prompt_field: str,
    batch_size: int,
    max_length: int,
    use_chat_template: bool,
    resume: bool,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as functional
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = read_jsonl(manifest)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    positive_ids, positive_details = encode_candidate_token_ids(tokenizer, POSITIVE_CANDIDATES)
    negative_ids, negative_details = encode_candidate_token_ids(tokenizer, NEGATIVE_CANDIDATES)
    prompts = [
        maybe_apply_chat_template(tokenizer, str(row[prompt_field]), use_chat_template)
        for row in rows
    ]
    lengths: List[int] = []
    for start in range(0, len(prompts), batch_size):
        encoded = tokenizer(prompts[start : start + batch_size], truncation=False, padding=False)
        lengths.extend(len(item) for item in encoded["input_ids"])
    truncated = [index for index, length in enumerate(lengths) if length > max_length]
    if truncated:
        raise ValueError(f"{len(truncated)} prompts exceed max_length={max_length}")

    state_path = output.with_suffix(".state.json")
    summary_path = output.with_suffix(".summary.json")
    payload = {
        "protocol": "phase39_next_token_and_prompt_output_features_v1",
        "manifest_sha256": sha256_file(manifest),
        "model": model_path,
        "num_rows": len(rows),
        "prompt_field": prompt_field,
        "max_length": max_length,
        "use_chat_template": use_chat_template,
        "positive_token_ids": positive_ids,
        "negative_token_ids": negative_ids,
        "feature_names": OUTPUT_FEATURE_NAMES,
    }
    extraction_fingerprint = fingerprint(payload)
    completed_rows = 0
    if resume:
        if not output.exists() or not state_path.exists():
            raise ValueError("Resume requires feature output and state")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if str(state.get("fingerprint")) != extraction_fingerprint:
            raise ValueError("Output-feature checkpoint fingerprint mismatch")
        features = np.load(output, mmap_mode="r+")
        if list(features.shape) != [len(rows), len(OUTPUT_FEATURE_NAMES)]:
            raise ValueError("Output-feature checkpoint shape mismatch")
        completed_rows = int(state["completed_rows"])
    else:
        if output.exists() or state_path.exists():
            raise ValueError("Feature output/state exists; use --resume or a new path")
        output.parent.mkdir(parents=True, exist_ok=True)
        features = np.lib.format.open_memmap(
            output,
            mode="w+",
            dtype=np.float32,
            shape=(len(rows), len(OUTPUT_FEATURE_NAMES)),
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        starts = list(range(completed_rows, len(rows), batch_size))
        for start in tqdm(starts, desc="output-features"):
            batch = tokenizer(
                prompts[start : start + batch_size],
                max_length=max_length,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch, use_cache=False)
            positions = batch["attention_mask"].sum(dim=1) - 1
            batch_positions = torch.arange(len(positions), device=device)
            next_logits = outputs.logits[batch_positions, positions, :].to(torch.float32)
            positive_mass = torch.logsumexp(next_logits[:, positive_ids], dim=1)
            negative_mass = torch.logsumexp(next_logits[:, negative_ids], dim=1)
            margin = positive_mass - negative_mass
            binary_log_probs = torch.log_softmax(
                torch.stack([negative_mass, positive_mass], dim=1), dim=1
            )
            binary_entropy = -torch.sum(binary_log_probs.exp() * binary_log_probs, dim=1)
            next_log_probs = torch.log_softmax(next_logits, dim=1)
            full_entropy = -torch.sum(next_log_probs.exp() * next_log_probs, dim=1)
            top1_log_probability = torch.max(next_log_probs, dim=1).values

            shifted_logits = outputs.logits[:, :-1, :].to(torch.float32).transpose(1, 2)
            shifted_labels = batch["input_ids"][:, 1:]
            token_nll = functional.cross_entropy(
                shifted_logits,
                shifted_labels,
                reduction="none",
            )
            shifted_mask = batch["attention_mask"][:, 1:].to(token_nll.dtype)
            prompt_mean_nll = torch.sum(token_nll * shifted_mask, dim=1) / torch.sum(
                shifted_mask, dim=1
            ).clamp_min(1.0)
            values = torch.stack(
                [
                    margin,
                    binary_entropy,
                    full_entropy,
                    prompt_mean_nll,
                    top1_log_probability,
                ],
                dim=1,
            )
            values_np = values.cpu().numpy().astype(np.float32, copy=False)
            stop = start + len(values_np)
            features[start:stop] = values_np
            features.flush()
            completed_rows = stop
            write_json_atomic(
                {
                    "fingerprint": extraction_fingerprint,
                    "fingerprint_payload": payload,
                    "shape": [len(rows), len(OUTPUT_FEATURE_NAMES)],
                    "completed_rows": completed_rows,
                    "complete": completed_rows == len(rows),
                },
                state_path,
            )
    summary = {
        **payload,
        "manifest": str(manifest),
        "output": str(output),
        "state_output": str(state_path),
        "fingerprint": extraction_fingerprint,
        "positive_candidates": positive_details,
        "negative_candidates": negative_details,
        "max_observed_tokens": max(lengths),
        "truncated_rows": 0,
    }
    write_json(summary, summary_path)
    return {**summary, "summary_output": str(summary_path)}


def fold_map(path: Path, primary_template: str) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    for row in read_jsonl(path):
        if str(row.get("template_id")) != primary_template:
            continue
        semantic_id = str(row["semantic_id"])
        if semantic_id in mapping:
            raise ValueError(f"Duplicate fold row for {semantic_id}")
        mapping[semantic_id] = int(row["semantic_fold"])
    return mapping


def labels_from_scores(
    scores: np.ndarray,
    *,
    threshold: float,
    positive_label: str,
    negative_label: str,
) -> np.ndarray:
    return np.where(scores > threshold, positive_label, negative_label)


def audit_logit_margins(
    *,
    margins_path: Path,
    manifest: Path,
    fold_manifest: Path,
    primary_template: str,
    fold_primary_template: Optional[str],
    positive_label: str,
    negative_label: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    margins = np.load(margins_path, mmap_mode="r")
    rows = read_jsonl(manifest)
    if margins.ndim != 1 or len(rows) != len(margins):
        raise ValueError("Logit-margin/manifest alignment mismatch")
    resolved_fold_template = fold_primary_template or primary_template
    folds = fold_map(fold_manifest, resolved_fold_template)
    templates = sorted({str(row["template_id"]) for row in rows})
    by_template_fold: Dict[Tuple[str, int], np.ndarray] = {}
    for template in templates:
        for fold in range(5):
            by_template_fold[(template, fold)] = np.asarray(
                [
                    index
                    for index, row in enumerate(rows)
                    if str(row["template_id"]) == template
                    and folds[str(row["semantic_id"])] == fold
                ],
                dtype=np.int64,
            )
    predictions: List[Dict[str, Any]] = []
    thresholds: List[Dict[str, Any]] = []
    for test_fold in range(5):
        validation_fold = (test_fold - 1) % 5
        validation_indices = by_template_fold[(primary_template, validation_fold)]
        validation_true = np.asarray(
            [str(rows[int(index)]["target_label"]) for index in validation_indices]
        )
        choice = choose_threshold_single(
            y_true=validation_true,
            scores=np.asarray(margins[validation_indices], dtype=np.float64),
            positive_label=positive_label,
            negative_label=negative_label,
        )
        thresholds.append(
            {
                "outer_test_fold": test_fold,
                "inner_validation_fold": validation_fold,
                "threshold": float(choice["threshold"]),
                "validation_metrics": choice["validation_metrics"],
            }
        )
        for template in templates:
            indices = by_template_fold[(template, test_fold)]
            scores = np.asarray(margins[indices], dtype=np.float64)
            for protocol, threshold in [
                ("fixed_zero", 0.0),
                ("id_calibrated", float(choice["threshold"])),
            ]:
                predicted = labels_from_scores(
                    scores,
                    threshold=threshold,
                    positive_label=positive_label,
                    negative_label=negative_label,
                )
                for index, prediction, score in zip(indices, predicted, scores):
                    row = rows[int(index)]
                    truth = str(row["target_label"])
                    predictions.append(
                        {
                            "model_id": margins_path.stem,
                            "run_id": "logit_margin_oof",
                            "selection_protocol": protocol,
                            "outer_test_fold": test_fold,
                            "eval_template": template,
                            "semantic_id": str(row["semantic_id"]),
                            "example_id": str(row["example_id"]),
                            "threshold": float(threshold),
                            "y_true": truth,
                            "y_pred": str(prediction),
                            "score": float(score),
                            "correct": truth == str(prediction),
                        }
                    )
    result = {
        "protocol": "phase38_next_token_logit_oof_audit_v1",
        "margins": str(margins_path),
        "manifest": str(manifest),
        "fold_manifest": str(fold_manifest),
        "primary_template": primary_template,
        "fold_primary_template": resolved_fold_template,
        "positive_label": positive_label,
        "negative_label": negative_label,
        "thresholds": thresholds,
        "aggregate_metrics": aggregate_metrics(predictions, positive_label=positive_label),
    }
    return result, predictions


def write_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 38 Same-Model Next-Token Logit Baseline",
        "",
        "This black-box baseline uses the model's next-token `true` versus `false` logit",
        "margin. `id_calibrated` thresholds are selected only on the previous-fold ID",
        "template; AUROC is threshold-free.",
        "",
        "| protocol | template | n | acc | AUROC | AUPRC | pred+ | entropy | FPR | FNR |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["aggregate_metrics"]:
        lines.append(
            f"| {row['selection_protocol']} | {row['eval_template']} | {row['n']} | "
            f"{row['accuracy']:.3f} | {row['auroc']:.3f} | {row['auprc']:.3f} | "
            f"{row['positive_pred_rate']:.3f} | {row['prediction_entropy']:.3f} | "
            f"{row['false_positive_rate']:.3f} | {row['false_negative_rate']:.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    extract = subparsers.add_parser("extract")
    extract.add_argument("--manifest", required=True)
    extract.add_argument("--model", required=True)
    extract.add_argument("--output", required=True)
    extract.add_argument("--prompt-field", default="prompt")
    extract.add_argument("--batch-size", type=int, default=8)
    extract.add_argument("--max-length", type=int, default=512)
    extract.add_argument("--no-chat-template", action="store_true")
    extract.add_argument("--resume", action="store_true")
    extract_features = subparsers.add_parser("extract-features")
    extract_features.add_argument("--manifest", required=True)
    extract_features.add_argument("--model", required=True)
    extract_features.add_argument("--output", required=True)
    extract_features.add_argument("--prompt-field", default="prompt")
    extract_features.add_argument("--batch-size", type=int, default=2)
    extract_features.add_argument("--max-length", type=int, default=512)
    extract_features.add_argument("--no-chat-template", action="store_true")
    extract_features.add_argument("--resume", action="store_true")
    audit = subparsers.add_parser("audit")
    audit.add_argument("--margins", required=True)
    audit.add_argument("--manifest", required=True)
    audit.add_argument("--fold-manifest", required=True)
    audit.add_argument("--primary-template", default="original_claim_plain")
    audit.add_argument("--fold-primary-template")
    audit.add_argument("--positive-label", default="truthful")
    audit.add_argument("--negative-label", default="false")
    audit.add_argument("--output-json", required=True)
    audit.add_argument("--predictions-jsonl", required=True)
    audit.add_argument("--report-md", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.command == "extract":
        result = extract_logit_margins(
            manifest=Path(args.manifest),
            model_path=args.model,
            output=Path(args.output),
            prompt_field=args.prompt_field,
            batch_size=args.batch_size,
            max_length=args.max_length,
            use_chat_template=not args.no_chat_template,
            resume=args.resume,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return
    if args.command == "extract-features":
        result = extract_output_features(
            manifest=Path(args.manifest),
            model_path=args.model,
            output=Path(args.output),
            prompt_field=args.prompt_field,
            batch_size=args.batch_size,
            max_length=args.max_length,
            use_chat_template=not args.no_chat_template,
            resume=args.resume,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return
    result, predictions = audit_logit_margins(
        margins_path=Path(args.margins),
        manifest=Path(args.manifest),
        fold_manifest=Path(args.fold_manifest),
        primary_template=args.primary_template,
        fold_primary_template=args.fold_primary_template,
        positive_label=args.positive_label,
        negative_label=args.negative_label,
    )
    write_json(result, Path(args.output_json))
    write_jsonl(predictions, Path(args.predictions_jsonl))
    write_report(result, Path(args.report_md))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
