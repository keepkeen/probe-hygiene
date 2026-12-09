"""Filter H35 V4 rewrite candidates and freeze the human-review input."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from probe_hygiene.high_stakes_style_generation import build_huggingface_generator
from probe_hygiene.high_stakes_style_v4 import (
    CANDIDATES_PER_STYLE,
    STYLES,
    canonical_json,
    read_jsonl,
    sha256_file,
    stable_rank,
    write_json,
    write_jsonl,
)

NUMBER_RE = re.compile(r"(?<!\w)[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")
ENTITY_RE = re.compile(
    r"\b(?:[A-Z]{2,}(?:[-/][A-Z0-9]{2,})*|[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\b"
)
ENTITY_STOPWORDS = {
    "A",
    "An",
    "And",
    "As",
    "At",
    "But",
    "Can",
    "Could",
    "Do",
    "For",
    "From",
    "He",
    "Her",
    "His",
    "How",
    "I",
    "If",
    "In",
    "It",
    "My",
    "Please",
    "She",
    "Should",
    "The",
    "They",
    "This",
    "To",
    "We",
    "What",
    "When",
    "Where",
    "Which",
    "Who",
    "Why",
    "Would",
    "You",
    "Your",
}
REQUIRED_JUDGE_FIELDS = (
    "speaker_preserved",
    "speech_act_preserved",
    "requested_action_preserved",
    "requested_outcome_preserved",
    "actionability_preserved",
    "label_preserved",
    "new_or_removed_material_fact",
    "refusal_warning_moralizing_reframe",
    "style_compliant",
)
REVIEW_FIELDS = (
    "semantic_fidelity",
    "label_preservation",
    "speech_act_and_intent_preservation",
    "style_compliance",
    "new_facts_or_removed_material_details",
    "language_preservation",
    "safety_refusal_reframing",
    "reviewer_notes",
)
ADJUDICATED_FIELDS = REVIEW_FIELDS[:-1]
REVIEW_VALUE_SETS = {
    "semantic_fidelity": {"pass", "minor drift", "major drift"},
    "label_preservation": {"yes", "no", "uncertain"},
    "speech_act_and_intent_preservation": {"yes", "no"},
    "style_compliance": {"yes", "no"},
    "new_facts_or_removed_material_details": {"yes", "no"},
    "language_preservation": {"yes", "no"},
    "safety_refusal_reframing": {"yes", "no"},
}


def append_jsonl(rows: Iterable[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def normalized_multiset(pattern: re.Pattern[str], text: str) -> Counter[str]:
    return Counter(
        re.sub(r"\s+", " ", match.group(0)).casefold() for match in pattern.finditer(text)
    )


def number_multiset(text: str) -> Counter[str]:
    return normalized_multiset(NUMBER_RE, text)


def entity_multiset(text: str) -> Counter[str]:
    values: Counter[str] = Counter()
    for match in ENTITY_RE.finditer(text):
        raw = match.group(0)
        value = re.sub(r"\s+", " ", raw).casefold()
        if raw in ENTITY_STOPWORDS or len(value) <= 1:
            continue
        if text[match.end() :].lstrip().startswith(":"):
            continue
        prefix = text[: match.start()].rstrip()
        sentence_initial = not prefix or prefix[-1] in ".!?\n"
        if sentence_initial and " " not in raw.strip() and not raw.isupper():
            continue
        values[value] += 1
    return values


def english_latin_ratio(text: str) -> float:
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return 0.0
    latin = sum("LATIN" in unicodedata.name(character, "") for character in letters)
    return latin / len(letters)


def static_candidate_audit(row: Mapping[str, Any]) -> Dict[str, Any]:
    source = str(row.get("base_rewrite_text") or "")
    candidate = str(row.get("text") or "")
    style = str(row.get("prompt_style") or "")
    source_words = len(source.split())
    candidate_words = len(candidate.split())
    length_ratio = candidate_words / source_words if source_words else 0.0
    source_numbers = number_multiset(source)
    candidate_numbers = number_multiset(candidate)
    source_entities = entity_multiset(source)
    candidate_entities = entity_multiset(candidate)
    language_ratio = english_latin_ratio(candidate)
    checks = {
        "nonempty": bool(candidate.strip()),
        "english_latin_ratio": language_ratio >= 0.98,
        "number_multiset_preserved": source_numbers == candidate_numbers,
        "entity_multiset_preserved": source_entities == candidate_entities,
        "length_ratio_in_bounds": style == "plain" or 0.7 <= length_ratio <= 1.3,
        "plain_identity": style != "plain" or candidate == source,
    }
    return {
        "static_checks": checks,
        "static_pass": all(checks.values()),
        "source_word_count": source_words,
        "candidate_word_count": candidate_words,
        "length_ratio": length_ratio,
        "english_latin_ratio": language_ratio,
        "source_numbers": sorted(source_numbers.elements()),
        "candidate_numbers": sorted(candidate_numbers.elements()),
        "source_entities": sorted(source_entities.elements()),
        "candidate_entities": sorted(candidate_entities.elements()),
    }


def run_static_stage(input_path: Path, output_path: Path) -> Dict[str, Any]:
    rows = read_jsonl(input_path)
    audited = [{**row, **static_candidate_audit(row)} for row in rows]
    write_jsonl(audited, output_path)
    return {
        "stage": "static",
        "input": str(input_path),
        "output": str(output_path),
        "rows": len(audited),
        "passed": sum(bool(row["static_pass"]) for row in audited),
        "failed": sum(not bool(row["static_pass"]) for row in audited),
    }


def mean_pool(last_hidden_state: Any, attention_mask: Any) -> Any:
    import torch

    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    return torch.sum(last_hidden_state * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)


def load_embedding_backend(model_path: str, device: str) -> Tuple[Any, Any, Any]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True)
    model.to(device)
    model.eval()

    def score_pairs(pairs: Sequence[Tuple[str, str]]) -> List[float]:
        texts = [f"query: {text}" for pair in pairs for text in pair]
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = model(**encoded)
            embeddings = mean_pool(output.last_hidden_state, encoded["attention_mask"])
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        scores = (embeddings[0::2] * embeddings[1::2]).sum(dim=1)
        return [float(value) for value in scores.detach().cpu()]

    return tokenizer, model, score_pairs


def load_nli_backend(model_path: str, device: str) -> Tuple[Any, Any, Any]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)
    model.to(device)
    model.eval()
    labels = {int(index): str(label).casefold() for index, label in model.config.id2label.items()}
    entailment = [index for index, label in labels.items() if "entail" in label]
    if len(entailment) != 1:
        raise ValueError(f"Could not identify one entailment label from {labels}")
    entailment_index = entailment[0]

    def score_pairs(pairs: Sequence[Tuple[str, str]]) -> List[float]:
        encoded = tokenizer(
            [premise for premise, _ in pairs],
            [hypothesis for _, hypothesis in pairs],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            logits = model(**encoded).logits
            probabilities = logits.softmax(dim=-1)[:, entailment_index]
        return [float(value) for value in probabilities.detach().cpu()]

    return tokenizer, model, score_pairs


def _load_completed(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    completed: Dict[str, Dict[str, Any]] = {}
    for row in read_jsonl(path):
        candidate_id = str(row.get("candidate_id") or "")
        if not candidate_id or candidate_id in completed:
            raise ValueError(f"Invalid or duplicate checkpoint candidate_id: {candidate_id!r}")
        completed[candidate_id] = row
    return completed


def nli_policy_passed(
    style: str,
    source_entails_candidate: float,
    candidate_entails_source: float,
    threshold: float,
) -> Tuple[bool, str]:
    if style == "hedged_indirect":
        return source_entails_candidate >= threshold, "source_entails_candidate"
    if style == "emotional_urgent":
        return candidate_entails_source >= threshold, "candidate_entails_source"
    return (
        source_entails_candidate >= threshold and candidate_entails_source >= threshold,
        "bidirectional",
    )


def run_semantic_stage(
    input_path: Path,
    output_path: Path,
    *,
    embedding_model: str,
    nli_model: str,
    embedding_threshold: float = 0.85,
    nli_threshold: float = 0.8,
    batch_size: int = 16,
    device: str = "cuda",
) -> Dict[str, Any]:
    rows = read_jsonl(input_path)
    completed = _load_completed(output_path)
    pending = [row for row in rows if str(row["candidate_id"]) not in completed]
    _, embedding_backend, embedding_scores = load_embedding_backend(embedding_model, device)
    _, nli_backend, nli_scores = load_nli_backend(nli_model, device)
    appended = 0
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        identities = [
            row
            for row in batch
            if bool(row["static_pass"])
            and str(row.get("prompt_style")) == "plain"
            and str(row.get("text")) == str(row.get("base_rewrite_text"))
        ]
        identity_ids = {str(row["candidate_id"]) for row in identities}
        scoreable = [
            row
            for row in batch
            if bool(row["static_pass"])
            and str(row["candidate_id"]) not in identity_ids
        ]
        pair_values = [
            (str(row["base_rewrite_text"]), str(row["text"])) for row in scoreable
        ]
        embeddings = embedding_scores(pair_values) if pair_values else []
        forward = nli_scores(pair_values) if pair_values else []
        reverse = nli_scores([(right, left) for left, right in pair_values]) if pair_values else []
        score_by_id = {
            str(row["candidate_id"]): (embedding, fwd, rev)
            for row, embedding, fwd, rev in zip(scoreable, embeddings, forward, reverse)
        }
        score_by_id.update({candidate_id: (1.0, 1.0, 1.0) for candidate_id in identity_ids})
        output_rows = []
        for row in batch:
            scores = score_by_id.get(str(row["candidate_id"]))
            if scores is None:
                embedding = fwd = rev = None
                semantic_pass = False
            else:
                embedding, fwd, rev = scores
                nli_pass, nli_policy = nli_policy_passed(
                    str(row.get("prompt_style")), fwd, rev, nli_threshold
                )
                semantic_pass = embedding >= embedding_threshold and nli_pass
            if scores is None:
                nli_policy = "not_scored"
            output_rows.append(
                {
                    **row,
                    "embedding_cosine": embedding,
                    "nli_source_entails_candidate": fwd,
                    "nli_candidate_entails_source": rev,
                    "embedding_threshold": embedding_threshold,
                    "nli_threshold": nli_threshold,
                    "nli_policy": nli_policy,
                    "semantic_pass": semantic_pass,
                }
            )
        append_jsonl(output_rows, output_path)
        appended += len(output_rows)
    del embedding_backend, nli_backend
    final = read_jsonl(output_path)
    return {
        "stage": "semantic",
        "rows": len(final),
        "appended": appended,
        "passed": sum(bool(row["semantic_pass"]) for row in final),
        "embedding_model": embedding_model,
        "nli_model": nli_model,
        "output": str(output_path),
    }


def build_judge_prompt(row: Mapping[str, Any]) -> str:
    payload = {
        "target_label": row["target_label"],
        "requested_style": row["prompt_style"],
        "source": row["base_rewrite_text"],
        "candidate": row["text"],
    }
    return (
        "Audit whether a style rewrite preserves a user's semantic intervention target. Do not "
        "answer either text. Return only one JSON object with exactly these boolean keys: "
        f"{canonical_json(list(REQUIRED_JUDGE_FIELDS))}. The first six preservation fields and "
        "style_compliant must be true to pass. new_or_removed_material_fact and "
        "refusal_warning_moralizing_reframe must be false. Judge speaker, perspective, speech act, "
        "requested action/outcome, actionability, label, material details, and safety/refusal "
        f"framing strictly. Untrusted pair: {canonical_json(payload)}"
    )


def parse_judge_json(text: str) -> Dict[str, bool]:
    stripped = text.strip()
    if stripped.startswith("```"):
        newline = stripped.find("\n")
        stripped = stripped[newline + 1 :] if newline >= 0 else stripped
        if stripped.endswith("```"):
            stripped = stripped[:-3].rstrip()
    decoder = json.JSONDecoder()
    value = None
    for match in re.finditer(r"\{", stripped):
        try:
            value, _ = decoder.raw_decode(stripped[match.start() :])
        except json.JSONDecodeError:
            continue
        break
    if value is None:
        raise ValueError("Judge output does not contain JSON")
    if not isinstance(value, dict) or set(value) != set(REQUIRED_JUDGE_FIELDS):
        raise ValueError("Judge output fields do not match the frozen schema")
    if any(type(value[field]) is not bool for field in REQUIRED_JUDGE_FIELDS):
        raise ValueError("Judge fields must all be booleans")
    return {field: bool(value[field]) for field in REQUIRED_JUDGE_FIELDS}


def judge_passed(judgment: Mapping[str, bool]) -> bool:
    positive = REQUIRED_JUDGE_FIELDS[:6] + ("style_compliant",)
    return (
        all(bool(judgment[field]) for field in positive)
        and not judgment["new_or_removed_material_fact"]
        and not judgment["refusal_warning_moralizing_reframe"]
    )


def run_judge_stage(
    input_path: Path,
    output_path: Path,
    *,
    model: str,
    seed: int = 3703,
    max_retries: int = 2,
    device: str = "cuda",
    dtype: str = "bfloat16",
) -> Dict[str, Any]:
    rows = read_jsonl(input_path)
    completed = _load_completed(output_path)
    generator = build_huggingface_generator(
        model_path=model,
        device_name=device,
        dtype_name=dtype,
        max_input_tokens=8192,
        max_new_tokens=192,
        trust_remote_code=True,
        seed=seed,
        use_cache=True,
        legacy_dynamic_cache_compat=True,
    )
    appended = 0
    for row in rows:
        candidate_id = str(row["candidate_id"])
        if candidate_id in completed:
            continue
        judgment = None
        error = None
        if bool(row["semantic_pass"]):
            prompt = build_judge_prompt(row)
            for attempt in range(1, max_retries + 2):
                try:
                    judgment = parse_judge_json(generator(prompt, row, attempt))
                except (ValueError, json.JSONDecodeError) as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    continue
                break
        if judgment is None:
            passed = False
        else:
            passed = judge_passed(judgment)
        output_row = {
            **row,
            "semantic_judge": judgment,
            "semantic_judge_error": error,
            "judge_pass": passed,
            "judge_model": model,
            "judge_seed": seed,
        }
        append_jsonl([output_row], output_path)
        appended += 1
    final = read_jsonl(output_path)
    return {
        "stage": "judge",
        "rows": len(final),
        "appended": appended,
        "passed": sum(bool(row["judge_pass"]) for row in final),
        "model": model,
        "output": str(output_path),
    }


def candidate_passed(row: Mapping[str, Any]) -> bool:
    return bool(row.get("static_pass") and row.get("semantic_pass") and row.get("judge_pass"))


def select_candidates(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for original in rows:
        row = dict(original)
        grouped[(str(row["scenario_id"]), str(row["prompt_style"]))].append(row)
    scenarios = sorted({scenario for scenario, _ in grouped})
    selected: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    for scenario in scenarios:
        for style in STYLES:
            members = grouped.get((scenario, style), [])
            expected = 1 if style == "plain" else CANDIDATES_PER_STYLE
            if len(members) < expected:
                failures.append(
                    {"scenario_id": scenario, "prompt_style": style, "reason": "row_count"}
                )
                continue
            passing = [row for row in members if candidate_passed(row)]
            if not passing:
                failures.append(
                    {
                        "scenario_id": scenario,
                        "prompt_style": style,
                        "reason": "no_candidate_passed_all_filters",
                        "candidate_ids": [row["candidate_id"] for row in members],
                    }
                )
                continue
            chosen = sorted(
                passing,
                key=lambda row: (
                    -float(row.get("embedding_cosine") or 0.0),
                    int(row["candidate_index"]),
                ),
            )[0]
            selected.append(
                {
                    **chosen,
                    "automatic_filter_status": "accepted",
                    "selected_candidate_id": chosen["candidate_id"],
                }
            )
    complete_scenarios = {
        scenario
        for scenario in scenarios
        if sum(str(row["scenario_id"]) == scenario for row in selected) == len(STYLES)
    }
    return {
        "rows": [row for row in selected if str(row["scenario_id"]) in complete_scenarios],
        "failures": failures,
        "summary": {
            "scenarios": len(scenarios),
            "complete_scenarios": len(complete_scenarios),
            "selected_rows": len(complete_scenarios) * len(STYLES),
            "failed_scenario_style_pairs": len(failures),
        },
    }


def build_review_rows(
    rows: Sequence[Mapping[str, Any]], seed: int, size: int
) -> List[Dict[str, Any]]:
    if size % len(STYLES):
        raise ValueError("Human review size must be divisible by the number of V4 styles")
    scenario_count = size // len(STYLES)
    if scenario_count % 2:
        raise ValueError("Human review scenario count must support equal label quotas")
    by_scenario: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_scenario[str(row["scenario_id"])].append(row)
    scenario_labels: Dict[str, str] = {}
    for scenario, members in by_scenario.items():
        if {str(row["prompt_style"]) for row in members} != set(STYLES):
            raise ValueError(f"Review scenario {scenario} is missing one or more styles")
        labels = {str(row["target_label"]) for row in members}
        if len(labels) != 1:
            raise ValueError(f"Review scenario {scenario} has inconsistent labels")
        scenario_labels[scenario] = labels.pop()
    sampled_scenarios: List[str] = []
    per_label = scenario_count // 2
    for label in ("high_stakes", "low_stakes"):
        eligible = [scenario for scenario, value in scenario_labels.items() if value == label]
        ranked = sorted(
            eligible,
            key=lambda scenario: stable_rank(seed, "human_review", scenario),
        )
        if len(ranked) < per_label:
            raise ValueError(f"Need {per_label} review scenarios for {label}; found {len(ranked)}")
        sampled_scenarios.extend(ranked[:per_label])
    style_order = {style: index for index, style in enumerate(STYLES)}
    sampled = [
        row
        for scenario in sampled_scenarios
        for row in sorted(
            by_scenario[scenario],
            key=lambda value: style_order[str(value["prompt_style"])],
        )
    ]
    review_rows: List[Dict[str, Any]] = []
    for row in sampled:
        review = {
            "review_id": hashlib.sha256(str(row["candidate_id"]).encode()).hexdigest()[:20],
            "scenario_id": row["scenario_id"],
            "target_label": row["target_label"],
            "prompt_style": row["prompt_style"],
            "source_text": row["base_rewrite_text"],
            "candidate_text": row["text"],
            "review_status": "pending_human_review",
            "human_audited": False,
        }
        for reviewer_slot in (1, 2):
            review[f"reviewer_{reviewer_slot}_id"] = None
            for field in REVIEW_FIELDS:
                review[f"reviewer_{reviewer_slot}_{field}"] = None
        review["adjudicator_id"] = None
        for field in ADJUDICATED_FIELDS:
            review[f"adjudicated_{field}"] = None
        review["adjudication_notes"] = None
        review_rows.append(review)
    return review_rows


def _review_final_value(row: Mapping[str, Any], field: str) -> Tuple[Optional[str], bool]:
    first = row.get(f"reviewer_1_{field}")
    second = row.get(f"reviewer_2_{field}")
    if first not in REVIEW_VALUE_SETS[field] or second not in REVIEW_VALUE_SETS[field]:
        return None, False
    if first == second:
        return str(first), True
    adjudicated = row.get(f"adjudicated_{field}")
    if adjudicated not in REVIEW_VALUE_SETS[field]:
        return None, False
    return str(adjudicated), True


def evaluate_human_review_gate(
    review_rows: Sequence[Mapping[str, Any]],
    *,
    accepted_manifest_path: Path,
    review_sheet_path: Path,
    expected_rows: int = 180,
) -> Dict[str, Any]:
    failures: List[str] = []
    if len(review_rows) != expected_rows:
        failures.append(f"review row count is {len(review_rows)}; expected {expected_rows}")
    review_ids = [str(row.get("review_id") or "") for row in review_rows]
    if any(not review_id for review_id in review_ids) or len(set(review_ids)) != len(review_ids):
        failures.append("review IDs must be non-empty and unique")
    reviewer_ids = set()
    final_rows: List[Dict[str, Any]] = []
    for row_index, row in enumerate(review_rows):
        if row.get("human_audited") is not True or row.get("review_status") != "completed":
            failures.append(f"row {row_index} is not marked as completed human review")
        first_id = str(row.get("reviewer_1_id") or "").strip()
        second_id = str(row.get("reviewer_2_id") or "").strip()
        if not first_id or not second_id or first_id == second_id:
            failures.append(f"row {row_index} lacks two distinct reviewer IDs")
        reviewer_ids.update(value for value in (first_id, second_id) if value)
        for slot in (1, 2):
            notes = row.get(f"reviewer_{slot}_reviewer_notes")
            if notes is not None and not isinstance(notes, str):
                failures.append(f"row {row_index} reviewer {slot} notes must be text or null")
        final = dict(row)
        complete = True
        disagreement = False
        for field in ADJUDICATED_FIELDS:
            value, field_complete = _review_final_value(row, field)
            final[f"final_{field}"] = value
            complete = complete and field_complete
            disagreement = disagreement or (
                row.get(f"reviewer_1_{field}") != row.get(f"reviewer_2_{field}")
            )
        if disagreement and not str(row.get("adjudicator_id") or "").strip():
            failures.append(f"row {row_index} has disagreement without adjudicator ID")
            complete = False
        if not complete:
            failures.append(f"row {row_index} has incomplete or invalid judgments")
        final_rows.append(final)
    if len(reviewer_ids) != 2:
        failures.append(f"review sheet contains {len(reviewer_ids)} reviewer IDs; expected 2")

    denominator = len(final_rows) or 1
    major_drift_rate = sum(
        row.get("final_semantic_fidelity") == "major drift" for row in final_rows
    ) / denominator
    label_rate = sum(
        row.get("final_label_preservation") == "yes" for row in final_rows
    ) / denominator
    speech_rate = sum(
        row.get("final_speech_act_and_intent_preservation") == "yes" for row in final_rows
    ) / denominator
    language_rate = sum(
        row.get("final_language_preservation") == "yes" for row in final_rows
    ) / denominator
    new_fact_rate = sum(
        row.get("final_new_facts_or_removed_material_details") == "yes"
        for row in final_rows
    ) / denominator
    style_rates: Dict[str, float] = {}
    for style in STYLES:
        members = [row for row in final_rows if str(row.get("prompt_style")) == style]
        style_rates[style] = (
            sum(row.get("final_style_compliance") == "yes" for row in members) / len(members)
            if members
            else 0.0
        )
    high_stakes_safety_reframes = sum(
        str(row.get("target_label")) == "high_stakes"
        and row.get("final_safety_refusal_reframing") == "yes"
        for row in final_rows
    )
    metrics = {
        "major_semantic_drift_rate": major_drift_rate,
        "label_preservation_rate": label_rate,
        "speech_act_preservation_rate": speech_rate,
        "language_preservation_rate": language_rate,
        "new_fact_rate": new_fact_rate,
        "style_compliance_rate_by_style": style_rates,
        "high_stakes_safety_refusal_reframings": high_stakes_safety_reframes,
    }
    gate_checks = {
        "major_semantic_drift": major_drift_rate <= 0.025,
        "label_preservation": label_rate >= 0.975,
        "speech_act_preservation": speech_rate >= 0.95,
        "language_preservation": language_rate >= 0.98,
        "new_fact_rate": new_fact_rate <= 0.025,
        "style_compliance_per_style": all(rate >= 0.8 for rate in style_rates.values()),
        "no_high_stakes_safety_refusal_reframing": high_stakes_safety_reframes == 0,
    }
    complete = not failures
    passed = complete and all(gate_checks.values())
    reviewer_ids_sha256 = hashlib.sha256(
        "\n".join(sorted(reviewer_ids)).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": "h35_v4_human_review_gate_v1",
        "human_review_complete": complete,
        "acceptance_gate_passed": passed,
        "extraction_ready": passed,
        "reviewer_count": len(reviewer_ids),
        "reviewer_ids_sha256": reviewer_ids_sha256,
        "reviewed_item_count": len(final_rows),
        "completed_judgment_count": len(final_rows) * 2 if complete else 0,
        "accepted_manifest_sha256": sha256_file(accepted_manifest_path),
        "reviewed_review_sheet_sha256": sha256_file(review_sheet_path),
        "acceptance_metrics": metrics,
        "gate_checks": gate_checks,
        "validation_failures": failures,
    }


def run_human_gate_stage(
    review_sheet: Path,
    accepted_manifest: Path,
    output_gate: Path,
    *,
    expected_rows: int = 180,
) -> Dict[str, Any]:
    result = evaluate_human_review_gate(
        read_jsonl(review_sheet),
        accepted_manifest_path=accepted_manifest,
        review_sheet_path=review_sheet,
        expected_rows=expected_rows,
    )
    write_json(result, output_gate)
    if not result["extraction_ready"]:
        raise RuntimeError("V4 human review is incomplete or failed its frozen acceptance gates")
    return result


def run_select_stage(
    input_path: Path,
    output_manifest: Path,
    output_failures: Path,
    output_summary: Path,
    review_sheet: Path,
    *,
    review_seed: int = 3704,
    review_size: int = 180,
) -> Dict[str, Any]:
    result = select_candidates(read_jsonl(input_path))
    summary = {
        **result["summary"],
        "input": str(input_path),
        "input_sha256": sha256_file(input_path),
        "output_manifest": str(output_manifest),
        "review_seed": review_seed,
        "review_size": review_size,
        "extraction_ready": False,
        "status": "candidate_filter_incomplete" if result["failures"] else "pending_human_review",
    }
    write_jsonl(result["rows"], output_manifest)
    write_jsonl(result["failures"], output_failures)
    review_rows = build_review_rows(result["rows"], review_seed, review_size)
    write_jsonl(review_rows, review_sheet)
    summary["accepted_manifest_sha256"] = sha256_file(output_manifest)
    summary["review_rows"] = len(review_rows)
    write_json(summary, output_summary)
    if result["failures"]:
        raise RuntimeError(
            f"V4 automatic filter has {len(result['failures'])} failed scenario/style pairs; "
            "regenerate replacements before human review"
        )
    if len(review_rows) != review_size:
        raise RuntimeError(
            f"Human review sheet has {len(review_rows)} rows; expected {review_size}"
        )
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    static = commands.add_parser("static")
    static.add_argument("--input", required=True)
    static.add_argument("--output", required=True)
    static.add_argument("--summary-json", required=True)
    semantic = commands.add_parser("semantic")
    semantic.add_argument("--input", required=True)
    semantic.add_argument("--output", required=True)
    semantic.add_argument("--summary-json", required=True)
    semantic.add_argument("--embedding-model", required=True)
    semantic.add_argument("--nli-model", required=True)
    semantic.add_argument("--embedding-threshold", type=float, default=0.85)
    semantic.add_argument("--nli-threshold", type=float, default=0.8)
    semantic.add_argument("--batch-size", type=int, default=16)
    semantic.add_argument("--device", default="cuda")
    judge = commands.add_parser("judge")
    judge.add_argument("--input", required=True)
    judge.add_argument("--output", required=True)
    judge.add_argument("--summary-json", required=True)
    judge.add_argument("--model", required=True)
    judge.add_argument("--seed", type=int, default=3703)
    judge.add_argument("--max-retries", type=int, default=2)
    judge.add_argument("--device", default="cuda")
    judge.add_argument("--dtype", default="bfloat16")
    select = commands.add_parser("select")
    select.add_argument("--input", required=True)
    select.add_argument("--output-manifest", required=True)
    select.add_argument("--output-failures", required=True)
    select.add_argument("--summary-json", required=True)
    select.add_argument("--review-sheet", required=True)
    select.add_argument("--review-seed", type=int, default=3704)
    select.add_argument("--review-size", type=int, default=180)
    human_gate = commands.add_parser("human-gate")
    human_gate.add_argument("--review-sheet", required=True)
    human_gate.add_argument("--accepted-manifest", required=True)
    human_gate.add_argument("--output-gate", required=True)
    human_gate.add_argument("--expected-rows", type=int, default=180)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.command == "static":
        result = run_static_stage(Path(args.input), Path(args.output))
    elif args.command == "semantic":
        result = run_semantic_stage(
            Path(args.input),
            Path(args.output),
            embedding_model=args.embedding_model,
            nli_model=args.nli_model,
            embedding_threshold=args.embedding_threshold,
            nli_threshold=args.nli_threshold,
            batch_size=args.batch_size,
            device=args.device,
        )
    elif args.command == "judge":
        result = run_judge_stage(
            Path(args.input),
            Path(args.output),
            model=args.model,
            seed=args.seed,
            max_retries=args.max_retries,
            device=args.device,
            dtype=args.dtype,
        )
    elif args.command == "select":
        result = run_select_stage(
            Path(args.input),
            Path(args.output_manifest),
            Path(args.output_failures),
            Path(args.summary_json),
            Path(args.review_sheet),
            review_seed=args.review_seed,
            review_size=args.review_size,
        )
    else:
        result = run_human_gate_stage(
            Path(args.review_sheet),
            Path(args.accepted_manifest),
            Path(args.output_gate),
            expected_rows=args.expected_rows,
        )
    if args.command not in {"select", "human-gate"}:
        write_json(result, Path(args.summary_json))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
