"""Extract and audit frozen E5 sentence embeddings for FEVER claims."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from probe_hygiene.activations import sha256_file, write_json_atomic, write_jsonl
from probe_hygiene.fever_nested_selection import (
    bootstrap_mean_ci_chunked,
    foldwise_discriminative_metrics,
    prediction_metrics,
    write_json,
)
from probe_hygiene.probe import read_jsonl
from probe_hygiene.robustness_controls import build_classifier
from probe_hygiene.threshold_margin_audit import decision_scores


def primary_rows(
    rows: Sequence[Mapping[str, Any]],
    primary_template: str,
) -> List[Dict[str, Any]]:
    output = [dict(row) for row in rows if str(row.get("template_id")) == primary_template]
    semantic_ids = [str(row["semantic_id"]) for row in output]
    if not output or len(set(semantic_ids)) != len(semantic_ids):
        raise ValueError("Primary-template rows must be nonempty and semantic-ID unique")
    return output


def extraction_fingerprint(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def extract_sentence_embeddings(
    *,
    manifest: Path,
    model_path: str,
    output: Path,
    metadata_output: Path,
    primary_template: str,
    text_field: str,
    prefix: str,
    batch_size: int,
    max_length: int,
    resume: bool,
) -> Dict[str, Any]:
    import torch
    from tqdm import tqdm
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    rows = primary_rows(read_jsonl(manifest), primary_template)
    texts = [prefix + str(row[text_field]) for row in rows]
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    lengths: List[int] = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(texts[start : start + batch_size], truncation=False, padding=False)
        lengths.extend(len(item) for item in encoded["input_ids"])
    truncated = [index for index, length in enumerate(lengths) if length > max_length]
    if truncated:
        raise ValueError(f"{len(truncated)} E5 inputs exceed max_length={max_length}")

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    hidden_size = int(config.hidden_size)
    shape = (len(rows), hidden_size)
    state_path = output.with_suffix(".state.json")
    summary_path = output.with_suffix(".summary.json")
    fingerprint_payload = {
        "manifest_sha256": sha256_file(manifest),
        "model": model_path,
        "primary_template": primary_template,
        "text_field": text_field,
        "prefix": prefix,
        "max_length": max_length,
        "shape": list(shape),
        "pooling": "attention_mask_mean_then_l2_normalize",
        "protocol": "phase38_e5_claim_embedding_v1",
    }
    fingerprint = extraction_fingerprint(fingerprint_payload)
    completed_rows = 0
    if resume:
        if not output.exists() or not state_path.exists():
            raise ValueError("Resume requires both embedding memmap and state")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if str(state.get("fingerprint")) != fingerprint:
            raise ValueError("Sentence-embedding checkpoint fingerprint mismatch")
        embeddings = np.load(output, mmap_mode="r+")
        if list(embeddings.shape) != list(shape):
            raise ValueError("Sentence-embedding checkpoint shape mismatch")
        completed_rows = int(state["completed_rows"])
    else:
        if output.exists() or state_path.exists():
            raise ValueError("Embedding output/state exists; use --resume or a new path")
        output.parent.mkdir(parents=True, exist_ok=True)
        embeddings = np.lib.format.open_memmap(
            output,
            mode="w+",
            dtype=np.float16,
            shape=shape,
        )
        write_jsonl(rows, metadata_output)

    model = AutoModel.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        starts = list(range(completed_rows, len(rows), batch_size))
        for start in tqdm(starts, desc="e5-encode"):
            batch = tokenizer(
                texts[start : start + batch_size],
                max_length=max_length,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            mask = batch["attention_mask"].to(outputs.last_hidden_state.dtype).unsqueeze(-1)
            pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            normalized = torch.nn.functional.normalize(pooled.to(torch.float32), p=2, dim=1)
            values = normalized.cpu().numpy().astype(np.float16)
            stop = start + len(values)
            embeddings[start:stop] = values
            embeddings.flush()
            completed_rows = stop
            write_json_atomic(
                {
                    "fingerprint": fingerprint,
                    "fingerprint_payload": fingerprint_payload,
                    "shape": list(shape),
                    "completed_rows": completed_rows,
                    "complete": completed_rows == len(rows),
                },
                state_path,
            )
    summary = {
        **fingerprint_payload,
        "manifest": str(manifest),
        "output": str(output),
        "metadata_output": str(metadata_output),
        "state_output": str(state_path),
        "fingerprint": fingerprint,
        "num_rows": len(rows),
        "max_observed_tokens": max(lengths),
        "truncated_rows": 0,
    }
    write_json(summary, summary_path)
    return {**summary, "summary_output": str(summary_path)}


def fold_map_from_manifest(
    path: Path,
    *,
    primary_template: str,
) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    for row in primary_rows(read_jsonl(path), primary_template):
        mapping[str(row["semantic_id"])] = int(row["semantic_fold"])
    return mapping


def nested_sentence_embedding_audit(
    *,
    embeddings_path: Path,
    metadata_path: Path,
    fold_manifest: Path,
    primary_template: str,
    c_values: Sequence[float],
    seed: int,
    positive_label: str,
    bootstrap_samples: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    embeddings = np.load(embeddings_path, mmap_mode="r")
    rows = read_jsonl(metadata_path)
    if embeddings.ndim != 2 or len(rows) != embeddings.shape[0]:
        raise ValueError("Sentence embedding/metadata alignment mismatch")
    fold_map = fold_map_from_manifest(fold_manifest, primary_template=primary_template)
    folds = [fold_map[str(row["semantic_id"])] for row in rows]
    labels = np.asarray([str(row["target_label"]) for row in rows])
    predictions: List[Dict[str, Any]] = []
    selections: List[Dict[str, Any]] = []
    for outer_index, test_fold in enumerate(range(5)):
        validation_fold = (outer_index - 1) % 5
        train_folds = [fold for fold in range(5) if fold not in {test_fold, validation_fold}]
        train_indices = np.asarray(
            [index for index, fold in enumerate(folds) if fold in train_folds], dtype=np.int64
        )
        validation_indices = np.asarray(
            [index for index, fold in enumerate(folds) if fold == validation_fold],
            dtype=np.int64,
        )
        refit_indices = np.asarray(
            [index for index, fold in enumerate(folds) if fold != test_fold], dtype=np.int64
        )
        test_indices = np.asarray(
            [index for index, fold in enumerate(folds) if fold == test_fold], dtype=np.int64
        )
        candidates = []
        for c_value in c_values:
            config = {"classifier": "logistic", "C": float(c_value)}
            model = build_classifier(config, seed + test_fold)
            model.fit(
                np.asarray(embeddings[train_indices], dtype=np.float32), labels[train_indices]
            )
            validation_predictions = model.predict(
                np.asarray(embeddings[validation_indices], dtype=np.float32)
            )
            candidates.append(
                {
                    "config": config,
                    "validation_accuracy": float(
                        np.mean(validation_predictions == labels[validation_indices])
                    ),
                }
            )
        selected = max(
            candidates,
            key=lambda row: (float(row["validation_accuracy"]), float(row["config"]["C"])),
        )
        selections.append(
            {
                "outer_test_fold": test_fold,
                "inner_validation_fold": validation_fold,
                **selected,
            }
        )
        model = build_classifier(selected["config"], seed + 100 + test_fold)
        model.fit(np.asarray(embeddings[refit_indices], dtype=np.float32), labels[refit_indices])
        x_test = np.asarray(embeddings[test_indices], dtype=np.float32)
        y_pred = np.asarray(model.predict(x_test))
        scores = decision_scores(model, x_test, positive_label)
        for index, prediction, score in zip(test_indices, y_pred, scores):
            row = rows[int(index)]
            predictions.append(
                {
                    "semantic_id": str(row["semantic_id"]),
                    "outer_test_fold": test_fold,
                    "y_true": str(row["target_label"]),
                    "y_pred": str(prediction),
                    "score": float(score),
                    "correct": str(row["target_label"]) == str(prediction),
                }
            )
    y_true = np.asarray([row["y_true"] for row in predictions])
    y_pred = np.asarray([row["y_pred"] for row in predictions])
    scores = np.asarray([row["score"] for row in predictions], dtype=np.float64)
    metrics = prediction_metrics(
        y_true=y_true,
        y_pred=y_pred,
        scores=scores,
        train_counts=Counter(str(item) for item in labels.tolist()),
        positive_label=positive_label,
    )
    metrics["prediction_label_tv"] = metrics.pop("prior_shift_tv_from_train")
    metrics["prediction_label_tv_reference"] = "observed_eval_labels"
    metrics.update(
        foldwise_discriminative_metrics(
            y_true=y_true,
            scores=scores,
            outer_folds=np.asarray(
                [int(row["outer_test_fold"]) for row in predictions], dtype=np.int64
            ),
            positive_label=positive_label,
        )
    )
    correctness = np.asarray([bool(row["correct"]) for row in predictions], dtype=np.float64)
    result = {
        "protocol": "phase38_frozen_e5_nested_v1",
        "embeddings": str(embeddings_path),
        "metadata": str(metadata_path),
        "fold_manifest": str(fold_manifest),
        "primary_template": primary_template,
        "c_values": [float(item) for item in c_values],
        "seed": seed,
        "num_rows": len(rows),
        "selections": selections,
        "metrics": metrics,
        "accuracy_bootstrap_95": bootstrap_mean_ci_chunked(
            correctness,
            samples=bootstrap_samples,
            seed=seed + 1000,
        ),
    }
    return result, predictions


def write_audit_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics = result["metrics"]
    lines = [
        "# Phase 38 Frozen E5 FEVER Baseline",
        "",
        "This is a claim-only, prompt-template-invariant frozen sentence-encoder baseline.",
        "Each outer fold repeats ID-only Logistic C selection before refitting.",
        "",
        f"- Fold manifest: `{result['fold_manifest']}`",
        f"- Accuracy: {metrics['accuracy']:.3f}",
        f"- Accuracy bootstrap 95%: {result['accuracy_bootstrap_95']}",
        f"- AUROC: {metrics['auroc']:.3f}",
        f"- AUPRC: {metrics['auprc']:.3f}",
        f"- Prediction entropy: {metrics['prediction_entropy']:.3f}",
        f"- Predicted positive rate: {metrics['positive_pred_rate']:.3f}",
        "",
        "| outer fold | validation fold | C | validation accuracy |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for row in result["selections"]:
        lines.append(
            f"| {row['outer_test_fold']} | {row['inner_validation_fold']} | "
            f"{row['config']['C']} | {row['validation_accuracy']:.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_float_csv(value: str) -> List[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    extract = subparsers.add_parser("extract")
    extract.add_argument("--manifest", required=True)
    extract.add_argument("--model", required=True)
    extract.add_argument("--output", required=True)
    extract.add_argument("--metadata-output", required=True)
    extract.add_argument("--primary-template", default="claim_plain")
    extract.add_argument("--text-field", default="claim")
    extract.add_argument("--prefix", default="query: ")
    extract.add_argument("--batch-size", type=int, default=32)
    extract.add_argument("--max-length", type=int, default=256)
    extract.add_argument("--resume", action="store_true")
    audit = subparsers.add_parser("audit")
    audit.add_argument("--embeddings", required=True)
    audit.add_argument("--metadata", required=True)
    audit.add_argument("--fold-manifest", required=True)
    audit.add_argument("--primary-template", default="claim_plain")
    audit.add_argument("--c-values", default="0.01,0.1,1,10")
    audit.add_argument("--seed", type=int, default=3805)
    audit.add_argument("--positive-label", default="truthful")
    audit.add_argument("--bootstrap-samples", type=int, default=20000)
    audit.add_argument("--output-json", required=True)
    audit.add_argument("--predictions-jsonl", required=True)
    audit.add_argument("--report-md", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.command == "extract":
        result = extract_sentence_embeddings(
            manifest=Path(args.manifest),
            model_path=args.model,
            output=Path(args.output),
            metadata_output=Path(args.metadata_output),
            primary_template=args.primary_template,
            text_field=args.text_field,
            prefix=args.prefix,
            batch_size=args.batch_size,
            max_length=args.max_length,
            resume=args.resume,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return
    result, predictions = nested_sentence_embedding_audit(
        embeddings_path=Path(args.embeddings),
        metadata_path=Path(args.metadata),
        fold_manifest=Path(args.fold_manifest),
        primary_template=args.primary_template,
        c_values=parse_float_csv(args.c_values),
        seed=args.seed,
        positive_label=args.positive_label,
        bootstrap_samples=args.bootstrap_samples,
    )
    write_json(result, Path(args.output_json))
    write_jsonl(predictions, Path(args.predictions_jsonl))
    write_audit_report(result, Path(args.report_md))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
