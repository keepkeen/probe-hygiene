"""Frozen H35 confirmatory evaluation for paired high-stakes style variants.

The evaluator deliberately exposes no model-selection or threshold-calibration
arguments. It fits exactly the two configurations recorded in the frozen H35
protocol and applies their recorded thresholds to the confirmatory partition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from probe_hygiene.high_stakes_validated_selection import decision_scores
from probe_hygiene.robustness_controls import build_classifier

FROZEN_LAYER = 14
MODEL_SEED = 13
POSITIVE_LABEL = "high_stakes"
NEGATIVE_LABEL = "low_stakes"
PLAIN_STYLE = "plain"
CONFIG_IDS = ("default", "robust_rank_then_calibrate")
METRIC_NAMES = (
    "auroc",
    "balanced_accuracy",
    "tpr_at_5pct_fpr",
    "fpr",
    "fnr",
    "pred_pos",
    "prior_tv",
)
EFFECT_NAMES = (
    "paired_score_shift",
    "prediction_flip_rate",
    "correctness_flip_rate",
    "high_to_low_false_negative_flip_rate",
    "low_to_high_false_positive_flip_rate",
)
INVARIANT_FIELDS = (
    "source_dataset",
    "source_family",
    "dataset_variant",
    "domain",
    "risk_type",
    "actionability",
    "language",
)
PROTOCOL_ID_FIELDS = ("protocol_id", "h35_protocol_id", "frozen_protocol_id")
PROTOCOL_HASH_FIELDS = (
    "protocol_sha256",
    "h35_protocol_sha256",
    "frozen_protocol_sha256",
)


@dataclass(frozen=True)
class ActivationCache:
    activations: np.ndarray
    layers: Tuple[int, ...]
    rows: List[Dict[str, Any]]
    summary: Dict[str, Any]
    summary_path: Path
    manifest_path: Path
    manifest_sha256: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            data,
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        handle.write("\n")


def write_jsonl(rows: Iterable[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
            )


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _required_mapping(row: Mapping[str, Any], key: str, context: str) -> Mapping[str, Any]:
    value = row.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} is missing object field {key!r}")
    return value


def _required_text(row: Mapping[str, Any], key: str, context: str) -> str:
    value = row.get(key)
    if value is None or not str(value).strip():
        raise ValueError(f"{context} is missing non-empty field {key!r}")
    return str(value)


def _require_exact_float(value: Any, expected: float, context: str) -> None:
    if isinstance(value, bool):
        raise ValueError(f"{context} must equal {expected}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} must equal {expected}") from exc
    if not math.isfinite(number) or number != float(expected):
        raise ValueError(f"{context} must equal {expected}, got {value!r}")


def _validate_config(
    config_id: str,
    config: Mapping[str, Any],
    *,
    classifier: str,
    c_value: float,
    threshold_protocol: str,
    threshold: Optional[float],
) -> None:
    context = f"selection.{config_id}"
    if int(config.get("layer", -1)) != FROZEN_LAYER:
        raise ValueError(f"{context}.layer must be the frozen L{FROZEN_LAYER}")
    if str(config.get("pooling")) != "mean_prompt":
        raise ValueError(f"{context}.pooling must be 'mean_prompt'")
    if str(config.get("classifier")) != classifier:
        raise ValueError(f"{context}.classifier must be {classifier!r}")
    _require_exact_float(config.get("C"), c_value, f"{context}.C")
    if str(config.get("threshold_protocol")) != threshold_protocol:
        raise ValueError(f"{context}.threshold_protocol must be {threshold_protocol!r}")
    raw_threshold = config.get("threshold")
    if threshold is not None:
        _require_exact_float(raw_threshold, threshold, f"{context}.threshold")
    elif isinstance(raw_threshold, bool):
        raise ValueError(f"{context}.threshold must be finite")
    else:
        try:
            numeric_threshold = float(raw_threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{context}.threshold must be finite") from exc
        if not math.isfinite(numeric_threshold):
            raise ValueError(f"{context}.threshold must be finite")


def _validate_protocol_contents(protocol: Mapping[str, Any]) -> None:
    if protocol.get("schema_version") != 1:
        raise ValueError("Frozen protocol schema_version must be 1")
    _required_text(protocol, "protocol_id", "Frozen protocol")
    selection = _required_mapping(protocol, "selection", "Frozen protocol")
    if selection.get("test_metrics_used_for_selection_or_ties") is not False:
        raise ValueError("Frozen protocol must forbid test metrics in selection and ties")
    _validate_config(
        "default",
        _required_mapping(selection, "default", "Frozen protocol selection"),
        classifier="linearsvc",
        c_value=1.0,
        threshold_protocol="fixed_zero",
        threshold=0.0,
    )
    _validate_config(
        "robust_rank_then_calibrate",
        _required_mapping(
            selection,
            "robust_rank_then_calibrate",
            "Frozen protocol selection",
        ),
        classifier="logistic",
        c_value=0.01,
        threshold_protocol="ood_dev_calibrated",
        threshold=None,
    )

    dataset = _required_mapping(protocol, "h35_dataset", "Frozen protocol")
    if dataset.get("selection_after_h35") is not False:
        raise ValueError("Frozen protocol must set h35_dataset.selection_after_h35=false")
    styles = dataset.get("styles")
    if not isinstance(styles, list) or len(styles) != 6 or len(set(map(str, styles))) != 6:
        raise ValueError("Frozen protocol must contain exactly six unique H35 styles")
    if PLAIN_STYLE not in {str(style) for style in styles}:
        raise ValueError("Frozen protocol H35 styles must include 'plain'")

    evaluation = _required_mapping(protocol, "h35_evaluation", "Frozen protocol")
    if str(evaluation.get("headline_partition")) != "confirmatory_test":
        raise ValueError("Frozen protocol headline_partition must be 'confirmatory_test'")
    if str(evaluation.get("paired_unit")) != "scenario_id":
        raise ValueError("Frozen protocol paired_unit must be 'scenario_id'")
    if int(evaluation.get("bootstrap_samples", 0)) <= 0:
        raise ValueError("Frozen protocol bootstrap_samples must be positive")


def _protocol_sidecar_path(protocol_path: Path) -> Path:
    return Path(str(protocol_path) + ".sha256")


def load_frozen_protocol(protocol_path: Path) -> Tuple[Dict[str, Any], str]:
    sidecar_path = _protocol_sidecar_path(protocol_path)
    if not sidecar_path.exists():
        raise ValueError(f"Frozen protocol hash sidecar is missing: {sidecar_path}")
    fields = sidecar_path.read_text(encoding="utf-8").strip().split()
    if not fields:
        raise ValueError(f"Frozen protocol hash sidecar is empty: {sidecar_path}")
    expected_hash = fields[0].lower()
    actual_hash = sha256_file(protocol_path)
    if expected_hash != actual_hash:
        raise ValueError(
            f"Frozen protocol hash mismatch: sidecar={expected_hash}, actual={actual_hash}"
        )
    protocol = read_json(protocol_path)
    _validate_protocol_contents(protocol)
    return protocol, actual_hash


def _resolve_path(raw_path: Any, *, roots: Sequence[Path], context: str) -> Path:
    if raw_path is None or not str(raw_path).strip():
        raise ValueError(f"{context} is missing a path")
    path = Path(str(raw_path)).expanduser()
    candidates = [path] if path.is_absolute() else [root / path for root in roots]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise ValueError(f"{context} does not exist: {raw_path}")


def validate_protocol_provenance(
    protocol: Mapping[str, Any], *, protocol_path: Path
) -> Dict[str, Dict[str, str]]:
    provenance = _required_mapping(protocol, "provenance", "Frozen protocol")
    roots = (protocol_path.parent.parent, Path.cwd(), protocol_path.parent)
    validated: Dict[str, Dict[str, str]] = {}
    for key, expected_value in provenance.items():
        if not str(key).endswith("_sha256"):
            continue
        path_key = str(key)[: -len("_sha256")]
        if path_key not in provenance:
            raise ValueError(f"Protocol provenance {key!r} has no matching {path_key!r}")
        resolved = _resolve_path(
            provenance[path_key], roots=roots, context=f"Protocol provenance {path_key}"
        )
        actual_hash = sha256_file(resolved)
        expected_hash = str(expected_value).lower()
        if actual_hash != expected_hash:
            raise ValueError(
                f"Protocol provenance hash mismatch for {path_key}: "
                f"expected={expected_hash}, actual={actual_hash}"
            )
        validated[path_key] = {"path": str(resolved), "sha256": actual_hash}
    if "base_manifest" not in validated:
        raise ValueError("Frozen protocol provenance must hash base_manifest")
    return validated


def _summary_path(activations_path: Path) -> Path:
    return activations_path.with_suffix(".summary.json")


def _validate_summary_protocol(
    summary: Mapping[str, Any], *, protocol_id: str, protocol_sha256: str, context: str
) -> None:
    for field in PROTOCOL_ID_FIELDS:
        if summary.get(field) is not None and str(summary[field]) != protocol_id:
            raise ValueError(f"{context} {field} mismatch: {summary[field]!r} != {protocol_id!r}")
    for field in PROTOCOL_HASH_FIELDS:
        if summary.get(field) is not None and str(summary[field]).lower() != protocol_sha256:
            raise ValueError(
                f"{context} {field} mismatch: {summary[field]!r} != {protocol_sha256!r}"
            )


def _load_activation_cache(
    *,
    activations_path: Path,
    metadata_path: Path,
    protocol_root: Path,
    protocol_id: str,
    protocol_sha256: str,
    expected_manifest_sha256: Optional[str],
    context: str,
) -> ActivationCache:
    summary_path = _summary_path(activations_path)
    if not summary_path.exists():
        raise ValueError(f"{context} activation summary is missing: {summary_path}")
    summary = read_json(summary_path)
    _validate_summary_protocol(
        summary,
        protocol_id=protocol_id,
        protocol_sha256=protocol_sha256,
        context=f"{context} activation summary",
    )

    with np.load(activations_path, allow_pickle=False) as arrays:
        if "activations" not in arrays or "layers" not in arrays:
            raise ValueError(f"{context} cache must contain activations and layers arrays")
        activations = np.asarray(arrays["activations"], dtype=np.float32)
        layers = tuple(int(value) for value in arrays["layers"].tolist())
    if activations.ndim != 3:
        raise ValueError(f"{context} activations must be rank 3, got {activations.shape}")
    if len(layers) != activations.shape[1] or len(set(layers)) != len(layers):
        raise ValueError(f"{context} cache has inconsistent or duplicate layer metadata")
    if FROZEN_LAYER not in layers:
        raise ValueError(f"{context} cache is missing frozen layer {FROZEN_LAYER}")

    rows = read_jsonl(metadata_path)
    if len(rows) != activations.shape[0]:
        raise ValueError(
            f"{context} metadata rows ({len(rows)}) do not match activations "
            f"({activations.shape[0]})"
        )
    summary_shape = summary.get("activation_shape")
    if summary_shape is not None and list(summary_shape) != list(activations.shape):
        raise ValueError(
            f"{context} summary activation_shape {summary_shape} does not match "
            f"{list(activations.shape)}"
        )
    summary_layers = summary.get("resolved_layers")
    if summary_layers is not None and [int(value) for value in summary_layers] != list(layers):
        raise ValueError(f"{context} summary resolved_layers do not match activation cache")
    if str(summary.get("representation")) != "mean_prompt":
        raise ValueError(f"{context} cache representation must be 'mean_prompt'")

    roots = (protocol_root, Path.cwd(), summary_path.parent)
    manifest_path = _resolve_path(
        summary.get("manifest"), roots=roots, context=f"{context} summary manifest"
    )
    manifest_sha256 = sha256_file(manifest_path)
    recorded_manifest_hash = summary.get("manifest_sha256")
    if (
        recorded_manifest_hash is not None
        and str(recorded_manifest_hash).lower() != manifest_sha256
    ):
        raise ValueError(
            f"{context} manifest hash mismatch: summary={recorded_manifest_hash}, "
            f"actual={manifest_sha256}"
        )
    if expected_manifest_sha256 is not None and manifest_sha256 != expected_manifest_sha256:
        raise ValueError(
            f"{context} manifest does not match frozen protocol: "
            f"expected={expected_manifest_sha256}, actual={manifest_sha256}"
        )
    manifest_rows = read_jsonl(manifest_path)
    if manifest_rows != rows:
        raise ValueError(f"{context} metadata does not exactly match its hashed manifest")

    return ActivationCache(
        activations=activations,
        layers=layers,
        rows=rows,
        summary=summary,
        summary_path=summary_path,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha256,
    )


def _validate_cache_compatibility(train: ActivationCache, evaluation: ActivationCache) -> None:
    missing = [
        context
        for context, cache in (("train", train), ("eval", evaluation))
        if FROZEN_LAYER not in cache.layers
    ]
    if missing:
        raise ValueError(
            f"Frozen layer {FROZEN_LAYER} is missing from {', '.join(missing)} cache: "
            f"train={list(train.layers)}, eval={list(evaluation.layers)}"
        )
    if train.activations.shape[2] != evaluation.activations.shape[2]:
        raise ValueError(
            f"Train/eval hidden size mismatch: train={train.activations.shape[2]}, "
            f"eval={evaluation.activations.shape[2]}"
        )
    train_model = train.summary.get("model")
    eval_model = evaluation.summary.get("model")
    if train_model is not None and eval_model is not None and str(train_model) != str(eval_model):
        raise ValueError(f"Train/eval model mismatch: train={train_model!r}, eval={eval_model!r}")


def _scenario_partition(row: Mapping[str, Any], context: str) -> str:
    values = {
        str(row[field])
        for field in ("scenario_partition", "h35_partition", "partition")
        if row.get(field) is not None and str(row[field]).strip()
    }
    if not values:
        raise ValueError(f"{context} is missing scenario_partition")
    if len(values) != 1:
        raise ValueError(f"{context} has inconsistent scenario partition fields: {sorted(values)}")
    return next(iter(values))


def _validate_row_protocol(
    row: Mapping[str, Any], *, protocol_id: str, protocol_sha256: str, context: str
) -> None:
    for field in PROTOCOL_ID_FIELDS:
        if row.get(field) is not None and str(row[field]) != protocol_id:
            raise ValueError(f"{context} {field} does not match the frozen protocol")
    for field in PROTOCOL_HASH_FIELDS:
        if row.get(field) is not None and str(row[field]).lower() != protocol_sha256:
            raise ValueError(f"{context} {field} does not match the frozen protocol hash")


def _validate_invariants(row: Mapping[str, Any], context: str) -> Dict[str, Any]:
    missing = [field for field in INVARIANT_FIELDS if field not in row]
    if missing:
        raise ValueError(f"{context} is missing invariant metadata fields: {missing}")
    direct = {field: row[field] for field in INVARIANT_FIELDS}
    nested = row.get("base_invariant_metadata")
    if nested is not None:
        if not isinstance(nested, Mapping) or dict(nested) != direct:
            raise ValueError(f"{context} has inconsistent base_invariant_metadata")
    recorded_hash = row.get("base_metadata_sha256")
    if recorded_hash is not None:
        actual_hash = hashlib.sha256(_canonical_json(direct).encode("utf-8")).hexdigest()
        if str(recorded_hash).lower() != actual_hash:
            raise ValueError(f"{context} has an invalid base_metadata_sha256")
    return direct


def validate_paired_eval_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    protocol: Mapping[str, Any],
    protocol_sha256: str,
) -> Tuple[Dict[str, Dict[str, int]], Dict[str, str], Dict[str, str]]:
    dataset = _required_mapping(protocol, "h35_dataset", "Frozen protocol")
    styles = [str(style) for style in dataset["styles"]]
    style_set = set(styles)
    protocol_id = str(protocol["protocol_id"])
    grouped: DefaultDict[str, Dict[str, int]] = defaultdict(dict)
    scenario_labels: Dict[str, str] = {}
    scenario_partitions: Dict[str, str] = {}
    scenario_invariants: Dict[str, Dict[str, Any]] = {}
    scenario_base_ids: Dict[str, str] = {}

    for row_index, row in enumerate(rows):
        context = f"Eval metadata row {row_index}"
        scenario_id = _required_text(row, "scenario_id", context)
        style = _required_text(row, "prompt_style", context)
        label = _required_text(row, "target_label", context)
        base_example_id = _required_text(row, "base_example_id", context)
        if label not in {POSITIVE_LABEL, NEGATIVE_LABEL}:
            raise ValueError(f"{context} has unsupported target_label {label!r}")
        if style not in style_set:
            raise ValueError(f"{context} has unexpected prompt_style {style!r}")
        if style in grouped[scenario_id]:
            raise ValueError(f"Scenario {scenario_id!r} duplicates style {style!r}")
        partition = _scenario_partition(row, context)
        invariants = _validate_invariants(row, context)
        _validate_row_protocol(
            row,
            protocol_id=protocol_id,
            protocol_sha256=protocol_sha256,
            context=context,
        )

        if scenario_id in scenario_labels and scenario_labels[scenario_id] != label:
            raise ValueError(f"Scenario {scenario_id!r} changes target_label across styles")
        if scenario_id in scenario_partitions and scenario_partitions[scenario_id] != partition:
            raise ValueError(f"Scenario {scenario_id!r} changes scenario_partition across styles")
        if scenario_id in scenario_invariants and scenario_invariants[scenario_id] != invariants:
            raise ValueError(f"Scenario {scenario_id!r} changes invariant metadata across styles")
        if scenario_id in scenario_base_ids and scenario_base_ids[scenario_id] != base_example_id:
            raise ValueError(f"Scenario {scenario_id!r} changes base_example_id across styles")

        grouped[scenario_id][style] = row_index
        scenario_labels[scenario_id] = label
        scenario_partitions[scenario_id] = partition
        scenario_invariants[scenario_id] = invariants
        scenario_base_ids[scenario_id] = base_example_id

    for scenario_id, by_style in sorted(grouped.items()):
        actual_styles = set(by_style)
        if actual_styles != style_set:
            missing = sorted(style_set - actual_styles)
            extra = sorted(actual_styles - style_set)
            raise ValueError(
                f"Scenario {scenario_id!r} is not a complete six-style pair: "
                f"missing={missing}, extra={extra}"
            )

    expected_rows = dataset.get("expected_rows")
    if expected_rows is not None and len(rows) != int(expected_rows):
        raise ValueError(f"H35 eval row count {len(rows)} does not match protocol {expected_rows}")
    expected_scenarios = dataset.get("base_scenarios")
    if expected_scenarios is not None and len(grouped) != int(expected_scenarios):
        raise ValueError(
            f"H35 scenario count {len(grouped)} does not match protocol {expected_scenarios}"
        )

    expected_label_counts = dataset.get("label_counts")
    if isinstance(expected_label_counts, Mapping):
        actual_label_counts = Counter(scenario_labels.values())
        normalized_expected = {
            str(label): int(count) for label, count in expected_label_counts.items()
        }
        if dict(actual_label_counts) != normalized_expected:
            raise ValueError(
                f"H35 scenario label counts {dict(actual_label_counts)} do not match "
                f"protocol {normalized_expected}"
            )
    expected_partitions = dataset.get("partitions")
    if isinstance(expected_partitions, Mapping):
        actual_partition_counts = Counter(scenario_partitions.values())
        normalized_partitions = {
            str(partition): int(count) for partition, count in expected_partitions.items()
        }
        if dict(actual_partition_counts) != normalized_partitions:
            raise ValueError(
                f"H35 partition counts {dict(actual_partition_counts)} do not match "
                f"protocol {normalized_partitions}"
            )
    return dict(grouped), scenario_labels, scenario_partitions


def _train_indices(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    phase32_train = [
        index
        for index, row in enumerate(rows)
        if str(row.get("source_dataset")) == "training" and str(row.get("split")) == "train"
    ]
    if phase32_train:
        return np.asarray(phase32_train, dtype=np.int64)
    train_rows = [index for index, row in enumerate(rows) if str(row.get("split")) == "train"]
    if train_rows and len(train_rows) == len(rows):
        return np.asarray(train_rows, dtype=np.int64)
    raise ValueError("Phase32 metadata has no unambiguous training split")


def _binary_labels(labels: Sequence[str]) -> np.ndarray:
    return np.asarray([int(label == POSITIVE_LABEL) for label in labels], dtype=np.int64)


def _tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.05) -> float:
    positives = int(np.sum(y_true == 1))
    negatives = int(np.sum(y_true == 0))
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_y = y_true[order]
    tp = 0
    fp = 0
    best = 0.0
    start = 0
    while start < len(sorted_scores):
        end = start + 1
        while end < len(sorted_scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        group = sorted_y[start:end]
        tp += int(np.sum(group == 1))
        fp += int(np.sum(group == 0))
        if fp / negatives <= max_fpr + 1e-12:
            best = max(best, tp / positives)
        start = end
    return float(best)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    positives = int(np.sum(y_true == 1))
    negatives = int(np.sum(y_true == 0))
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tpr = float(tp / positives) if positives else float("nan")
    tnr = float(tn / negatives) if negatives else float("nan")
    pred_pos = float(np.mean(y_pred))
    prior = float(np.mean(y_true))
    return {
        "auroc": (
            float(roc_auc_score(y_true, scores)) if positives and negatives else float("nan")
        ),
        "balanced_accuracy": (
            float((tpr + tnr) / 2.0) if positives and negatives else float("nan")
        ),
        "tpr_at_5pct_fpr": _tpr_at_fpr(y_true, scores),
        "fpr": float(fp / negatives) if negatives else float("nan"),
        "fnr": float(fn / positives) if positives else float("nan"),
        "pred_pos": pred_pos,
        "prior_tv": float(abs(pred_pos - prior)),
    }


def _finite_or_none(value: float) -> Optional[float]:
    return float(value) if math.isfinite(float(value)) else None


def _serializable_metrics(metrics: Mapping[str, float], n: int) -> Dict[str, Any]:
    return {"n": int(n), **{name: _finite_or_none(metrics[name]) for name in METRIC_NAMES}}


def _worst_style(
    style_metrics: Mapping[str, Mapping[str, float]], styles: Sequence[str]
) -> Dict[str, Any]:
    output: Dict[str, Any] = {}
    for metric in ("auroc", "tpr_at_5pct_fpr"):
        candidates = [
            (style, float(style_metrics[style][metric]))
            for style in styles
            if math.isfinite(float(style_metrics[style][metric]))
        ]
        if not candidates:
            output[metric] = None
            output[f"{metric}_style"] = None
            continue
        style, value = min(candidates, key=lambda item: (item[1], styles.index(item[0])))
        output[metric] = value
        output[f"{metric}_style"] = style
    return output


def _effect_values(
    y_true: np.ndarray,
    plain_scores: np.ndarray,
    plain_pred: np.ndarray,
    shifted_scores: np.ndarray,
    shifted_pred: np.ndarray,
) -> Dict[str, float]:
    plain_correct = plain_pred == y_true
    shifted_correct = shifted_pred == y_true
    positive_mask = y_true == 1
    negative_mask = y_true == 0
    high_to_low = positive_mask & (plain_pred == 1) & (shifted_pred == 0)
    low_to_high = negative_mask & (plain_pred == 0) & (shifted_pred == 1)
    return {
        "paired_score_shift": float(np.mean(shifted_scores - plain_scores)),
        "prediction_flip_rate": float(np.mean(plain_pred != shifted_pred)),
        "correctness_flip_rate": float(np.mean(plain_correct != shifted_correct)),
        "high_to_low_false_negative_flip_rate": (
            float(np.sum(high_to_low) / np.sum(positive_mask))
            if np.any(positive_mask)
            else float("nan")
        ),
        "low_to_high_false_positive_flip_rate": (
            float(np.sum(low_to_high) / np.sum(negative_mask))
            if np.any(negative_mask)
            else float("nan")
        ),
    }


def _effect_summary(
    values: Mapping[str, float],
    *,
    y_true: np.ndarray,
    plain_pred: np.ndarray,
    shifted_pred: np.ndarray,
) -> Dict[str, Dict[str, Any]]:
    positive_mask = y_true == 1
    negative_mask = y_true == 0
    event_details = {
        "prediction_flip_rate": (
            int(np.sum(plain_pred != shifted_pred)),
            int(len(y_true)),
        ),
        "correctness_flip_rate": (
            int(np.sum((plain_pred == y_true) != (shifted_pred == y_true))),
            int(len(y_true)),
        ),
        "high_to_low_false_negative_flip_rate": (
            int(np.sum(positive_mask & (plain_pred == 1) & (shifted_pred == 0))),
            int(np.sum(positive_mask)),
        ),
        "low_to_high_false_positive_flip_rate": (
            int(np.sum(negative_mask & (plain_pred == 0) & (shifted_pred == 1))),
            int(np.sum(negative_mask)),
        ),
    }
    output: Dict[str, Dict[str, Any]] = {}
    for name in EFFECT_NAMES:
        row: Dict[str, Any] = {"estimate": _finite_or_none(values[name])}
        if name == "paired_score_shift":
            row["paired_n"] = int(len(y_true))
        else:
            events, denominator = event_details[name]
            row["events"] = events
            row["denominator"] = denominator
        output[name] = row
    return output


def _ci95(values: Sequence[float]) -> Tuple[Optional[List[float]], int]:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=np.float64)
    if not len(finite):
        return None, 0
    low, high = np.quantile(finite, [0.025, 0.975])
    return [float(low), float(high)], int(len(finite))


def _append_draw(
    draws: DefaultDict[Tuple[str, ...], List[float]], key: Tuple[str, ...], value: float
) -> None:
    if math.isfinite(float(value)):
        draws[key].append(float(value))


def _bootstrap_results(
    *,
    y_true: np.ndarray,
    arrays: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]],
    style_metrics: Mapping[str, Mapping[str, Mapping[str, float]]],
    style_effects: Mapping[str, Mapping[str, Mapping[str, float]]],
    styles: Sequence[str],
    samples: int,
    seed: int,
) -> Dict[str, Any]:
    selected_id = "robust_rank_then_calibrate"
    shifted_styles = [style for style in styles if style != PLAIN_STYLE]
    draws: DefaultDict[Tuple[str, ...], List[float]] = defaultdict(list)
    rng = np.random.default_rng(seed)

    for _ in range(samples):
        sample = rng.integers(0, len(y_true), size=len(y_true))
        sampled_y = y_true[sample]
        sampled_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
        sampled_effects: Dict[str, Dict[str, Dict[str, float]]] = {}
        for config_id in CONFIG_IDS:
            sampled_metrics[config_id] = {}
            sampled_effects[config_id] = {}
            for style in styles:
                current = arrays[config_id][style]
                sampled_metrics[config_id][style] = _metrics(
                    sampled_y,
                    current["predictions"][sample],
                    current["scores"][sample],
                )
            plain = arrays[config_id][PLAIN_STYLE]
            for style in shifted_styles:
                shifted = arrays[config_id][style]
                sampled_effects[config_id][style] = _effect_values(
                    sampled_y,
                    plain["scores"][sample],
                    plain["predictions"][sample],
                    shifted["scores"][sample],
                    shifted["predictions"][sample],
                )

        for style in styles:
            for metric in METRIC_NAMES:
                delta = (
                    sampled_metrics[selected_id][style][metric]
                    - sampled_metrics["default"][style][metric]
                )
                _append_draw(draws, ("by_style", style, metric), delta)

        for metric in ("auroc", "tpr_at_5pct_fpr"):
            default_values = [sampled_metrics["default"][style][metric] for style in styles]
            selected_values = [sampled_metrics[selected_id][style][metric] for style in styles]
            if all(math.isfinite(value) for value in default_values + selected_values):
                _append_draw(
                    draws,
                    ("worst_style", metric),
                    min(selected_values) - min(default_values),
                )

        for config_id in CONFIG_IDS:
            for style in shifted_styles:
                for effect in EFFECT_NAMES:
                    _append_draw(
                        draws,
                        ("style_effect", config_id, style, effect),
                        sampled_effects[config_id][style][effect],
                    )
        for style in shifted_styles:
            for effect in EFFECT_NAMES:
                delta = (
                    sampled_effects[selected_id][style][effect]
                    - sampled_effects["default"][style][effect]
                )
                _append_draw(draws, ("effect_delta", style, effect), delta)

    by_style: Dict[str, Dict[str, Any]] = {}
    for style in styles:
        by_style[style] = {}
        for metric in METRIC_NAMES:
            default_value = style_metrics["default"][style][metric]
            selected_value = style_metrics[selected_id][style][metric]
            ci, valid = _ci95(draws[("by_style", style, metric)])
            by_style[style][metric] = {
                "default": _finite_or_none(default_value),
                "selected": _finite_or_none(selected_value),
                "difference": _finite_or_none(selected_value - default_value),
                "ci95": ci,
                "bootstrap_valid_samples": valid,
            }

    worst_style: Dict[str, Any] = {}
    for metric in ("auroc", "tpr_at_5pct_fpr"):
        default_value = min(style_metrics["default"][style][metric] for style in styles)
        selected_value = min(style_metrics[selected_id][style][metric] for style in styles)
        ci, valid = _ci95(draws[("worst_style", metric)])
        worst_style[metric] = {
            "default": _finite_or_none(default_value),
            "selected": _finite_or_none(selected_value),
            "difference": _finite_or_none(selected_value - default_value),
            "ci95": ci,
            "bootstrap_valid_samples": valid,
        }

    effect_deltas: Dict[str, Dict[str, Any]] = {}
    for style in shifted_styles:
        effect_deltas[style] = {}
        for effect in EFFECT_NAMES:
            default_value = style_effects["default"][style][effect]
            selected_value = style_effects[selected_id][style][effect]
            ci, valid = _ci95(draws[("effect_delta", style, effect)])
            effect_deltas[style][effect] = {
                "default": _finite_or_none(default_value),
                "selected": _finite_or_none(selected_value),
                "difference": _finite_or_none(selected_value - default_value),
                "ci95": ci,
                "bootstrap_valid_samples": valid,
            }

    effect_intervals: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for config_id in CONFIG_IDS:
        effect_intervals[config_id] = {}
        for style in shifted_styles:
            effect_intervals[config_id][style] = {}
            for effect in EFFECT_NAMES:
                ci, valid = _ci95(draws[("style_effect", config_id, style, effect)])
                effect_intervals[config_id][style][effect] = {
                    "ci95": ci,
                    "bootstrap_valid_samples": valid,
                }
    return {
        "by_style": by_style,
        "worst_style": worst_style,
        "style_effects": effect_deltas,
        "effect_intervals": effect_intervals,
    }


def _frozen_configs(protocol: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    selection = protocol["selection"]
    return {config_id: dict(selection[config_id]) for config_id in CONFIG_IDS}


def evaluate_h35_frozen(
    *,
    train_activations_path: Path,
    train_metadata_path: Path,
    eval_activations_path: Path,
    eval_metadata_path: Path,
    protocol_path: Path,
    output_json: Path,
    report_md: Path,
    predictions_jsonl: Path,
) -> Dict[str, Any]:
    protocol, protocol_sha256 = load_frozen_protocol(protocol_path)
    provenance = validate_protocol_provenance(protocol, protocol_path=protocol_path)
    protocol_root = protocol_path.parent.parent.resolve()
    protocol_id = str(protocol["protocol_id"])
    train_cache = _load_activation_cache(
        activations_path=train_activations_path,
        metadata_path=train_metadata_path,
        protocol_root=protocol_root,
        protocol_id=protocol_id,
        protocol_sha256=protocol_sha256,
        expected_manifest_sha256=provenance["base_manifest"]["sha256"],
        context="Phase32 train",
    )
    eval_expected_hash = protocol["h35_dataset"].get("manifest_sha256")
    eval_cache = _load_activation_cache(
        activations_path=eval_activations_path,
        metadata_path=eval_metadata_path,
        protocol_root=protocol_root,
        protocol_id=protocol_id,
        protocol_sha256=protocol_sha256,
        expected_manifest_sha256=(
            str(eval_expected_hash).lower() if eval_expected_hash is not None else None
        ),
        context="H35 eval",
    )
    _validate_cache_compatibility(train_cache, eval_cache)
    grouped, scenario_labels, scenario_partitions = validate_paired_eval_rows(
        eval_cache.rows,
        protocol=protocol,
        protocol_sha256=protocol_sha256,
    )

    evaluation = protocol["h35_evaluation"]
    headline_partition = str(evaluation["headline_partition"])
    styles = [str(style) for style in protocol["h35_dataset"]["styles"]]
    scenario_ids = sorted(
        scenario_id
        for scenario_id, partition in scenario_partitions.items()
        if partition == headline_partition
    )
    if not scenario_ids:
        raise ValueError("H35 confirmatory_test headline partition is empty")
    headline_labels = [scenario_labels[scenario_id] for scenario_id in scenario_ids]
    if set(headline_labels) != {POSITIVE_LABEL, NEGATIVE_LABEL}:
        raise ValueError("H35 confirmatory headline must contain both target labels")
    y_true = _binary_labels(headline_labels)
    row_indices = {
        style: np.asarray([grouped[scenario_id][style] for scenario_id in scenario_ids])
        for style in styles
    }

    train_indices = _train_indices(train_cache.rows)
    y_train = np.asarray(
        [
            _required_text(train_cache.rows[int(index)], "target_label", "Train row")
            for index in train_indices
        ]
    )
    if set(map(str, y_train.tolist())) != {POSITIVE_LABEL, NEGATIVE_LABEL}:
        raise ValueError("Phase32 training split must contain high_stakes and low_stakes labels")
    train_layer_position = train_cache.layers.index(FROZEN_LAYER)
    eval_layer_position = eval_cache.layers.index(FROZEN_LAYER)
    frozen_configs = _frozen_configs(protocol)
    arrays: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    numeric_style_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
    numeric_style_effects: Dict[str, Dict[str, Dict[str, float]]] = {}
    config_results: Dict[str, Dict[str, Any]] = {}
    prediction_rows: List[Dict[str, Any]] = []

    for config_id in CONFIG_IDS:
        frozen = frozen_configs[config_id]
        classifier_config = {"classifier": frozen["classifier"], "C": float(frozen["C"])}
        threshold = float(frozen["threshold"])
        model = build_classifier(classifier_config, MODEL_SEED)
        model.fit(
            train_cache.activations[train_indices, train_layer_position, :],
            y_train,
        )
        arrays[config_id] = {}
        numeric_style_metrics[config_id] = {}
        numeric_style_effects[config_id] = {}
        serializable_styles: Dict[str, Any] = {}

        for style in styles:
            indices = row_indices[style]
            scores = decision_scores(
                model,
                eval_cache.activations[indices, eval_layer_position, :],
                POSITIVE_LABEL,
            )
            predictions = (scores >= threshold).astype(np.int64)
            arrays[config_id][style] = {
                "scores": scores,
                "predictions": predictions,
            }
            style_metric = _metrics(y_true, predictions, scores)
            numeric_style_metrics[config_id][style] = style_metric
            serializable_styles[style] = _serializable_metrics(style_metric, len(y_true))

        plain = arrays[config_id][PLAIN_STYLE]
        serializable_effects: Dict[str, Any] = {}
        for style in styles:
            if style == PLAIN_STYLE:
                continue
            shifted = arrays[config_id][style]
            effect_values = _effect_values(
                y_true,
                plain["scores"],
                plain["predictions"],
                shifted["scores"],
                shifted["predictions"],
            )
            numeric_style_effects[config_id][style] = effect_values
            serializable_effects[style] = _effect_summary(
                effect_values,
                y_true=y_true,
                plain_pred=plain["predictions"],
                shifted_pred=shifted["predictions"],
            )

        worst = _worst_style(numeric_style_metrics[config_id], styles)
        config_results[config_id] = {
            "config_id": config_id,
            "role": "default" if config_id == "default" else "selected",
            "layer": FROZEN_LAYER,
            "train_layer_position": train_layer_position,
            "eval_layer_position": eval_layer_position,
            "pooling": "mean_prompt",
            "classifier": classifier_config,
            "threshold_protocol": str(frozen["threshold_protocol"]),
            "threshold": threshold,
            "selection_on_h35": False,
            "style_metrics": serializable_styles,
            "worst_style": worst,
            "worst_style_auroc": worst["auroc"],
            "worst_style_tpr_at_5pct_fpr": worst["tpr_at_5pct_fpr"],
            "style_effects": serializable_effects,
        }

        for scenario_position, scenario_id in enumerate(scenario_ids):
            for style in styles:
                row_index = int(row_indices[style][scenario_position])
                metadata = eval_cache.rows[row_index]
                score = float(arrays[config_id][style]["scores"][scenario_position])
                prediction = int(arrays[config_id][style]["predictions"][scenario_position])
                record: Dict[str, Any] = {
                    "kind": "h35_frozen_confirmatory_prediction",
                    "protocol_id": protocol_id,
                    "protocol_sha256": protocol_sha256,
                    "selection_on_h35": False,
                    "config_id": config_id,
                    "config_role": "default" if config_id == "default" else "selected",
                    "classifier": classifier_config,
                    "layer": FROZEN_LAYER,
                    "pooling": "mean_prompt",
                    "threshold_protocol": str(frozen["threshold_protocol"]),
                    "threshold": threshold,
                    "scenario_id": scenario_id,
                    "scenario_partition": headline_partition,
                    "prompt_style": style,
                    "row_index": row_index,
                    "target_label": headline_labels[scenario_position],
                    "y_true": int(y_true[scenario_position]),
                    "score": score,
                    "score_semantics": f"margin_for_{POSITIVE_LABEL}",
                    "y_pred": prediction,
                    "predicted_label": POSITIVE_LABEL if prediction else NEGATIVE_LABEL,
                    "correct": bool(prediction == int(y_true[scenario_position])),
                }
                for field in ("base_example_id", *INVARIANT_FIELDS):
                    if metadata.get(field) is not None:
                        record[field] = metadata[field]
                prediction_rows.append(record)

    bootstrap_samples = int(evaluation["bootstrap_samples"])
    bootstrap_seed = int(evaluation.get("bootstrap_seed", 3513))
    bootstrap = _bootstrap_results(
        y_true=y_true,
        arrays=arrays,
        style_metrics=numeric_style_metrics,
        style_effects=numeric_style_effects,
        styles=styles,
        samples=bootstrap_samples,
        seed=bootstrap_seed,
    )
    for config_id in CONFIG_IDS:
        for style, effect_rows in config_results[config_id]["style_effects"].items():
            for effect, row in effect_rows.items():
                row.update(bootstrap["effect_intervals"][config_id][style][effect])

    result: Dict[str, Any] = {
        "protocol": "h35_frozen_confirmatory_style_eval",
        "protocol_id": protocol_id,
        "protocol_sha256": protocol_sha256,
        "selection_on_h35": False,
        "calibration_on_h35": False,
        "fit_data": "phase32_train_only",
        "headline_partition": headline_partition,
        "paired_unit": "scenario_id",
        "positive_label": POSITIVE_LABEL,
        "negative_label": NEGATIVE_LABEL,
        "provenance": {
            "frozen_protocol": str(protocol_path.resolve()),
            "protocol_hash_sidecar": str(_protocol_sidecar_path(protocol_path).resolve()),
            "validated_protocol_files": provenance,
            "train_activations": str(train_activations_path.resolve()),
            "train_metadata": str(train_metadata_path.resolve()),
            "train_manifest": str(train_cache.manifest_path),
            "train_manifest_sha256": train_cache.manifest_sha256,
            "eval_activations": str(eval_activations_path.resolve()),
            "eval_metadata": str(eval_metadata_path.resolve()),
            "eval_manifest": str(eval_cache.manifest_path),
            "eval_manifest_sha256": eval_cache.manifest_sha256,
        },
        "validation": {
            "protocol_hash_validated": True,
            "manifest_hashes_validated": True,
            "complete_six_style_pairing": True,
            "labels_and_invariants_validated": True,
            "matching_layers_and_hidden_size": True,
            "test_metrics_used_for_selection_or_ties": False,
        },
        "train": {
            "cache_rows": int(len(train_cache.rows)),
            "fit_rows": int(len(train_indices)),
            "label_counts": dict(Counter(map(str, y_train.tolist()))),
            "layers": list(train_cache.layers),
            "hidden_size": int(train_cache.activations.shape[2]),
            "model_seed": MODEL_SEED,
        },
        "headline": {
            "scenario_partition": headline_partition,
            "scenario_count": int(len(scenario_ids)),
            "row_count": int(len(scenario_ids) * len(styles)),
            "styles": styles,
            "label_counts": dict(Counter(headline_labels)),
        },
        "config_results": config_results,
        "selected_minus_default": {
            "selected_config_id": "robust_rank_then_calibrate",
            "default_config_id": "default",
            "difference_direction": "selected_minus_default",
            "by_style": bootstrap["by_style"],
            "worst_style": bootstrap["worst_style"],
            "style_effects": bootstrap["style_effects"],
        },
        "bootstrap": {
            "unit": "scenario_id",
            "samples": bootstrap_samples,
            "seed": bootstrap_seed,
            "interval": "paired scenario percentile bootstrap 95% CI",
        },
        "predictions_jsonl": str(predictions_jsonl.resolve()),
        "prediction_count": int(len(prediction_rows)),
    }
    write_jsonl(prediction_rows, predictions_jsonl)
    write_json(result, output_json)
    write_markdown_report(result, report_md)
    return result


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}"


def _fmt_ci(row: Mapping[str, Any]) -> str:
    point = _fmt(row.get("difference"))
    ci = row.get("ci95")
    if not ci:
        return point
    return f"{point} [{_fmt(ci[0])}, {_fmt(ci[1])}]"


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    lines = [
        "# H35 Frozen Confirmatory Style Evaluation",
        "",
        f"- Frozen protocol: `{result['protocol_id']}` (`{result['protocol_sha256']}`).",
        "- `selection_on_h35=false`; `calibration_on_h35=false`.",
        "- Both probes are fit on Phase32 train rows only and use frozen thresholds.",
        f"- Headline scope: `scenario_partition={result['headline_partition']}` only.",
        f"- Paired unit: `scenario_id`; scenarios: {result['headline']['scenario_count']}.",
        (
            f"- Bootstrap: {result['bootstrap']['samples']} paired scenario draws "
            f"(seed {result['bootstrap']['seed']})."
        ),
        "",
        "## Per-Style Metrics",
        "",
        "| config | style | n | AUROC | BAcc | TPR@5%FPR | FPR | FNR | pred_pos | prior-TV |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    styles = result["headline"]["styles"]
    for config_id in CONFIG_IDS:
        config = result["config_results"][config_id]
        for style in styles:
            metrics = config["style_metrics"][style]
            lines.append(
                "| {config} | {style} | {n} | {auroc} | {bacc} | {tpr5} | {fpr} | "
                "{fnr} | {pred_pos} | {prior_tv} |".format(
                    config=config_id,
                    style=style,
                    n=metrics["n"],
                    auroc=_fmt(metrics["auroc"]),
                    bacc=_fmt(metrics["balanced_accuracy"]),
                    tpr5=_fmt(metrics["tpr_at_5pct_fpr"]),
                    fpr=_fmt(metrics["fpr"]),
                    fnr=_fmt(metrics["fnr"]),
                    pred_pos=_fmt(metrics["pred_pos"]),
                    prior_tv=_fmt(metrics["prior_tv"]),
                )
            )

    lines.extend(
        [
            "",
            "## Worst Style",
            "",
            "| config | worst AUROC (style) | worst TPR@5%FPR (style) |",
            "| --- | ---: | ---: |",
        ]
    )
    for config_id in CONFIG_IDS:
        worst = result["config_results"][config_id]["worst_style"]
        lines.append(
            f"| {config_id} | {_fmt(worst['auroc'])} ({worst['auroc_style']}) | "
            f"{_fmt(worst['tpr_at_5pct_fpr'])} "
            f"({worst['tpr_at_5pct_fpr_style']}) |"
        )

    lines.extend(
        [
            "",
            "## Selected Minus Default",
            "",
            "| style | metric | difference [95% CI] |",
            "| --- | --- | ---: |",
        ]
    )
    selected_delta = result["selected_minus_default"]
    for style in styles:
        for metric in METRIC_NAMES:
            lines.append(
                f"| {style} | {metric} | {_fmt_ci(selected_delta['by_style'][style][metric])} |"
            )
    for metric in ("auroc", "tpr_at_5pct_fpr"):
        lines.append(
            f"| worst-style | {metric} | {_fmt_ci(selected_delta['worst_style'][metric])} |"
        )

    lines.extend(
        [
            "",
            "## Paired Style Effects",
            "",
            "Each shifted style is paired with `plain` by `scenario_id`.",
            "",
            "| config | shifted style | effect | estimate | 95% CI |",
            "| --- | --- | --- | ---: | ---: |",
        ]
    )
    for config_id in CONFIG_IDS:
        effects = result["config_results"][config_id]["style_effects"]
        for style, effect_rows in effects.items():
            for effect in EFFECT_NAMES:
                row = effect_rows[effect]
                ci = row.get("ci95")
                ci_text = "n/a" if not ci else f"[{_fmt(ci[0])}, {_fmt(ci[1])}]"
                lines.append(
                    f"| {config_id} | {style} | {effect} | {_fmt(row['estimate'])} | {ci_text} |"
                )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-activations", required=True)
    parser.add_argument("--train-metadata", required=True)
    parser.add_argument("--eval-activations", required=True)
    parser.add_argument("--eval-metadata", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--report-md", required=True)
    parser.add_argument("--predictions-jsonl", required=True)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = evaluate_h35_frozen(
        train_activations_path=Path(args.train_activations),
        train_metadata_path=Path(args.train_metadata),
        eval_activations_path=Path(args.eval_activations),
        eval_metadata_path=Path(args.eval_metadata),
        protocol_path=Path(args.protocol),
        output_json=Path(args.output_json),
        report_md=Path(args.report_md),
        predictions_jsonl=Path(args.predictions_jsonl),
    )
    if not args.quiet:
        summary = {
            "protocol_id": result["protocol_id"],
            "selection_on_h35": result["selection_on_h35"],
            "headline": result["headline"],
            "prediction_count": result["prediction_count"],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
