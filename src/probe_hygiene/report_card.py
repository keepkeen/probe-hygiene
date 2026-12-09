"""Build a Probe Reliability report card from existing result artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from probe_hygiene.confound_ranking import DEFAULT_WEIGHTS, class_count, rank_single_result


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(data: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def parse_labeled_path(raw: str) -> Tuple[str, Path]:
    if "=" not in raw:
        path = Path(raw)
        return path.stem, path
    label, path = raw.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"Missing label in input: {raw}")
    return label, Path(path)


def parse_row_label(label: str) -> Tuple[str, str]:
    parts = [part.strip() for part in label.split("|")]
    if len(parts) >= 2 and parts[0] and parts[1]:
        return parts[0], parts[1]
    return label.strip(), ""


def fmt_number(value: Optional[float], digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def find_metric_row(
    rows: Sequence[Mapping[str, Any]],
    split: str,
    layer: int,
    task: Optional[str] = None,
    target: Optional[str] = None,
) -> Optional[Mapping[str, Any]]:
    matches = []
    for row in rows:
        if str(row.get("split", "")) != split:
            continue
        if int(row.get("layer", -10_000)) != layer:
            continue
        if task is not None and str(row.get("task", "")) != task:
            continue
        if target is not None and str(row.get("target", "")) != target:
            continue
        matches.append(row)
    if not matches:
        return None
    return matches[0]


def accuracy(row: Optional[Mapping[str, Any]]) -> Optional[float]:
    if row is None:
        return None
    return float(row.get("accuracy", row.get("balanced_accuracy", 0.0)))


def target_chance_from_result(result: Mapping[str, Any], layer: int) -> float:
    row = find_metric_row(
        result.get("linear_probes", []),
        split="random",
        layer=layer,
        task="target_label",
    )
    if row is None:
        return 0.5
    return 1.0 / float(max(1, class_count(row)))


def top_confound_from_result(result: Mapping[str, Any], label: str, layer: int) -> Optional[Dict[str, Any]]:
    ranking = rank_single_result(
        label=label,
        result=result,
        target="target_label",
        target_chance=target_chance_from_result(result, layer),
        weights=DEFAULT_WEIGHTS,
    )
    ranked = ranking.get("ranked_confounds", [])
    if not ranked:
        return None
    return dict(ranked[0])


def top_confound_from_ranking(ranking: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    aggregate = ranking.get("aggregate_ranking", [])
    if not aggregate:
        return None
    row = dict(aggregate[0])
    row["confound"] = row.get("confound", "")
    row["risk_score"] = float(row.get("mean_risk_score", row.get("max_risk_score", 0.0)))
    return row


def choose_top_confound(
    result: Mapping[str, Any],
    label: str,
    benchmark: str,
    layer: int,
    ranking_by_label: Mapping[str, Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    for key in (label, benchmark):
        if key in ranking_by_label:
            ranked = top_confound_from_ranking(ranking_by_label[key])
            if ranked is not None:
                return ranked
    return top_confound_from_result(result, label, layer)


def best_counterfactual_erasure(result: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if result is None:
        return None
    candidates = [
        row
        for row in result.get("residualized_probes", [])
        if str(row.get("split", "")) == "counterfactual"
        and str(row.get("target", "target_label")) == "target_label"
    ]
    if not candidates:
        return None
    row = max(
        candidates,
        key=lambda item: (
            float(item.get("accuracy", 0.0)),
            -float(item.get("confound_leakage_accuracy", 1.0)),
        ),
    )
    method = row.get("erasure_method")
    if method is None and "ridge_alpha" in row:
        method = "ridge_residual"
    leakage_accuracy = row.get("confound_leakage_accuracy")
    leakage_balanced_accuracy = row.get("confound_leakage_balanced_accuracy", leakage_accuracy)
    return {
        "method": method,
        "removed_feature": row.get("residualized_feature"),
        "layer": int(row.get("layer", -1)),
        "accuracy": float(row.get("accuracy", 0.0)),
        "balanced_accuracy": float(row.get("balanced_accuracy", row.get("accuracy", 0.0))),
        "leakage_accuracy": float(leakage_accuracy) if leakage_accuracy is not None else None,
        "leakage_balanced_accuracy": (
            float(leakage_balanced_accuracy) if leakage_balanced_accuracy is not None else None
        ),
    }


def causal_specificity_warning(result: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if result is None:
        return None
    cosines = [
        row
        for row in result.get("direction_cosines", [])
        if {str(row.get("left")), str(row.get("right"))} and (
            str(row.get("left")) == "target_label" or str(row.get("right")) == "target_label"
        )
        and str(row.get("left_family")) != "random"
        and str(row.get("right_family")) != "random"
    ]
    if not cosines:
        return None
    nearest = max(cosines, key=lambda row: abs(float(row.get("cosine", 0.0))))
    nearest_name = (
        str(nearest.get("right"))
        if str(nearest.get("left")) == "target_label"
        else str(nearest.get("left"))
    )
    target_rows = [
        row for row in result.get("interventions", []) if str(row.get("direction_id")) == "target_label"
    ]
    confound_rows = [
        row for row in result.get("interventions", []) if str(row.get("direction_id")) == nearest_name
    ]
    max_alpha = max([float(row.get("alpha", 0.0)) for row in target_rows], default=0.0)
    target_at_alpha = next(
        (row for row in target_rows if float(row.get("alpha", 0.0)) == max_alpha),
        None,
    )
    confound_at_alpha = next(
        (row for row in confound_rows if float(row.get("alpha", 0.0)) == max_alpha),
        None,
    )
    same_curve_at_alpha = False
    target_accuracy_delta = None
    confound_accuracy_delta = None
    target_margin_delta = None
    confound_margin_delta = None
    if target_at_alpha is not None and confound_at_alpha is not None:
        target_accuracy_delta = float(target_at_alpha.get("target_accuracy_delta", 0.0))
        confound_accuracy_delta = float(confound_at_alpha.get("target_accuracy_delta", 0.0))
        target_margin_delta = float(target_at_alpha.get("signed_margin_mean_delta", 0.0))
        confound_margin_delta = float(confound_at_alpha.get("signed_margin_mean_delta", 0.0))
        same_curve_at_alpha = (
            abs(
                float(target_at_alpha.get("target_accuracy", 0.0))
                - float(confound_at_alpha.get("target_accuracy", 0.0))
            )
            < 1e-6
            and abs(
                float(target_at_alpha.get("signed_margin_mean_delta", 0.0))
                - float(confound_at_alpha.get("signed_margin_mean_delta", 0.0))
            )
            < 1e-6
        )
    cosine = float(nearest.get("cosine", 0.0))

    matched_effect = False
    nontrivial_effect = False
    if target_accuracy_delta is not None and confound_accuracy_delta is not None:
        if target_accuracy_delta > 0.0:
            effect_ratio = confound_accuracy_delta / target_accuracy_delta
            matched_effect = effect_ratio >= 0.80 and confound_accuracy_delta >= 0.05
            nontrivial_effect = effect_ratio >= 0.50 and confound_accuracy_delta >= 0.05
    if not matched_effect and target_margin_delta is not None and confound_margin_delta is not None:
        if target_margin_delta > 0.0:
            margin_ratio = confound_margin_delta / target_margin_delta
            matched_effect = margin_ratio >= 0.80 and confound_margin_delta > 0.0
            nontrivial_effect = nontrivial_effect or (
                margin_ratio >= 0.50 and confound_margin_delta > 0.0
            )

    if same_curve_at_alpha or matched_effect or abs(cosine) >= 0.95:
        status = f"not specific: target aligns with {nearest_name}"
    elif nontrivial_effect or abs(cosine) >= 0.75:
        status = f"warning: target partly aligns with {nearest_name}"
    else:
        status = f"no strong confound alignment; nearest {nearest_name}"
    return {
        "nearest_confound": nearest_name,
        "cosine": cosine,
        "max_alpha": max_alpha,
        "target_accuracy_at_max_alpha": (
            float(target_at_alpha.get("target_accuracy")) if target_at_alpha else None
        ),
        "same_curve_at_max_alpha": same_curve_at_alpha,
        "target_accuracy_delta_at_max_alpha": target_accuracy_delta,
        "confound_accuracy_delta_at_max_alpha": confound_accuracy_delta,
        "target_signed_margin_delta_at_max_alpha": target_margin_delta,
        "confound_signed_margin_delta_at_max_alpha": confound_margin_delta,
        "status": status,
    }


def reliability_verdict(row: Mapping[str, Any]) -> str:
    baseline_acc = row.get("confounded_id_accuracy")
    if baseline_acc is None:
        baseline_acc = row.get("random_accuracy")
    counterfactual_acc = row.get("counterfactual_accuracy")
    shuffle_acc = row.get("shuffle_counterfactual_accuracy")
    causal = row.get("causal_specificity")
    if baseline_acc is None or counterfactual_acc is None:
        return "incomplete"
    overstatement = float(baseline_acc) - float(counterfactual_acc)
    if shuffle_acc is not None and float(counterfactual_acc) <= float(shuffle_acc) + 0.05 and overstatement >= 0.20:
        return "strong warning"
    if causal and "not specific" in str(causal.get("status", "")):
        return "causal warning"
    if overstatement >= 0.20:
        return "warning"
    if float(counterfactual_acc) >= 0.60 and overstatement <= 0.10:
        return "more robust"
    return "mixed"


def summarize_report_row(
    label: str,
    result: Mapping[str, Any],
    layer: int,
    ranking_by_label: Mapping[str, Mapping[str, Any]],
    erasure_by_label: Mapping[str, Mapping[str, Any]],
    causal_by_label: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    benchmark, model = parse_row_label(label)
    random_row = find_metric_row(
        result.get("linear_probes", []), "random", layer, task="target_label"
    )
    grouped_random_row = find_metric_row(
        result.get("linear_probes", []), "grouped_random", layer, task="target_label"
    )
    confounded_row = find_metric_row(
        result.get("linear_probes", []), "confounded_id", layer, task="target_label"
    )
    counterfactual_row = find_metric_row(
        result.get("linear_probes", []), "counterfactual", layer, task="target_label"
    )
    shuffle_row = find_metric_row(
        result.get("label_shuffle_controls", []), "counterfactual", layer, task="target_label"
    )
    random_acc = accuracy(random_row)
    grouped_random_acc = accuracy(grouped_random_row)
    confounded_acc = accuracy(confounded_row)
    counterfactual_acc = accuracy(counterfactual_row)
    shuffle_acc = accuracy(shuffle_row)
    top_confound = choose_top_confound(result, label, benchmark, layer, ranking_by_label)
    erasure = best_counterfactual_erasure(
        erasure_by_label.get(label) or erasure_by_label.get(benchmark)
    )
    causal = causal_specificity_warning(causal_by_label.get(label) or causal_by_label.get(benchmark))
    erasure_gain = None
    if erasure is not None and counterfactual_acc is not None:
        erasure_gain = float(erasure["accuracy"]) - float(counterfactual_acc)
    summary = {
        "label": label,
        "benchmark": benchmark,
        "model": model,
        "layer": int(layer),
        "num_rows": int(result.get("num_rows", 0)),
        "naive_row_random_accuracy": random_acc,
        "random_accuracy": random_acc,
        "grouped_random_accuracy": grouped_random_acc,
        "confounded_id_accuracy": confounded_acc,
        "counterfactual_accuracy": counterfactual_acc,
        "random_to_counterfactual_drop": (
            float(random_acc) - float(counterfactual_acc)
            if random_acc is not None and counterfactual_acc is not None
            else None
        ),
        "grouped_random_to_counterfactual_drop": (
            float(grouped_random_acc) - float(counterfactual_acc)
            if grouped_random_acc is not None and counterfactual_acc is not None
            else None
        ),
        "confounded_to_counterfactual_drop": (
            float(confounded_acc) - float(counterfactual_acc)
            if confounded_acc is not None and counterfactual_acc is not None
            else None
        ),
        "shuffle_counterfactual_accuracy": shuffle_acc,
        "counterfactual_minus_shuffle": (
            float(counterfactual_acc) - float(shuffle_acc)
            if counterfactual_acc is not None and shuffle_acc is not None
            else None
        ),
        "top_confound": top_confound,
        "best_counterfactual_erasure": erasure,
        "erasure_gain": erasure_gain,
        "causal_specificity": causal,
    }
    summary["verdict"] = reliability_verdict(summary)
    return summary


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Probe Reliability Report Card",
        "",
        "This table aggregates existing Probe Hygiene artifacts. It is a report-card view, not a scalar score.",
        "",
        "## Main Table",
        "",
        "| benchmark | model | layer | naive row-random | grouped random | confounded-id | counterfactual | conf->cf drop | shuffle cf | top confound | erasure recovery | causal specificity | verdict |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |",
    ]
    for row in result["rows"]:
        top = row.get("top_confound") or {}
        top_text = "n/a"
        if top:
            top_text = f"{top.get('confound')} ({fmt_number(top.get('risk_score'))})"
        erasure = row.get("best_counterfactual_erasure") or {}
        erasure_text = "n/a"
        if erasure:
            erasure_text = (
                f"{erasure.get('accuracy'):.3f} via {erasure.get('method')} "
                f"on {erasure.get('removed_feature')} L{erasure.get('layer')} "
                f"(leak {fmt_number(erasure.get('leakage_accuracy'))})"
            )
        causal = row.get("causal_specificity") or {}
        causal_text = causal.get("status", "n/a")
        if causal:
            causal_text = f"{causal_text}; cos {causal.get('cosine'):.3f}"
        lines.append(
            "| {benchmark} | {model} | {layer} | {random} | {grouped_random} | "
            "{confounded} | {counterfactual} | {drop} | {shuffle} | {top} | "
            "{erasure} | {causal} | {verdict} |".format(
                benchmark=row["benchmark"],
                model=row["model"] or "n/a",
                layer=row["layer"],
                random=fmt_number(row.get("random_accuracy")),
                grouped_random=fmt_number(row.get("grouped_random_accuracy")),
                confounded=fmt_number(row.get("confounded_id_accuracy")),
                counterfactual=fmt_number(row.get("counterfactual_accuracy")),
                drop=fmt_number(row.get("confounded_to_counterfactual_drop")),
                shuffle=fmt_number(row.get("shuffle_counterfactual_accuracy")),
                top=top_text,
                erasure=erasure_text,
                causal=causal_text,
                verdict=row["verdict"],
            )
        )
    lines.extend(
        [
            "",
            "## Reading The Columns",
            "",
            "- `naive row-random`: row-level random-split target-probe accuracy; this can leak repeated `semantic_id` variants across train/test and should not be treated as the main generalization baseline.",
            "- `grouped random`: random-split target-probe accuracy after grouping by `semantic_id`, where available.",
            "- `confounded-id`: in-distribution heldout accuracy under the deliberately confounded audit split.",
            "- `counterfactual`: target-probe accuracy under target-preserving template counterfactuals.",
            "- `conf->cf drop`: confounded-id minus counterfactual accuracy; larger values indicate shortcut dependence under the controlled counterfactual shift.",
            "- `shuffle cf`: label-shuffle control on the counterfactual split where available.",
            "- `top confound`: highest-risk audited confound, using provided ranking JSON when available and otherwise recomputing from the probe result.",
            "- `erasure recovery`: best available counterfactual target accuracy after linear erasure/residualization, with leakage shown in parentheses.",
            "- `causal specificity`: warning from an available target-vs-confound steering/logit-margin control.",
            "",
            "## Verdict Heuristic",
            "",
            "- `strong warning`: high random-split accuracy collapses to near shuffle under counterfactual shift.",
            "- `warning`: counterfactual performance is substantially below random performance.",
            "- `causal warning`: a causal-specificity control shows the target direction aligns with an audited confound.",
            "- `mixed`: evidence is neither cleanly robust nor a complete collapse.",
            "- `more robust`: counterfactual performance stays close to random performance.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_report_card(
    input_paths: Sequence[Tuple[str, Path]],
    output_json: Path,
    report_markdown: Optional[Path] = None,
    ranking_paths: Sequence[Tuple[str, Path]] = (),
    erasure_paths: Sequence[Tuple[str, Path]] = (),
    causal_paths: Sequence[Tuple[str, Path]] = (),
    layer: int = 28,
) -> Dict[str, Any]:
    ranking_by_label = {label: read_json(path) for label, path in ranking_paths}
    erasure_by_label = {label: read_json(path) for label, path in erasure_paths}
    causal_by_label = {label: read_json(path) for label, path in causal_paths}
    rows = [
        summarize_report_row(
            label=label,
            result=read_json(path),
            layer=layer,
            ranking_by_label=ranking_by_label,
            erasure_by_label=erasure_by_label,
            causal_by_label=causal_by_label,
        )
        for label, path in input_paths
    ]
    result = {
        "layer": int(layer),
        "inputs": [{"label": label, "path": str(path)} for label, path in input_paths],
        "rankings": [{"label": label, "path": str(path)} for label, path in ranking_paths],
        "erasures": [{"label": label, "path": str(path)} for label, path in erasure_paths],
        "causal_controls": [{"label": label, "path": str(path)} for label, path in causal_paths],
        "rows": rows,
    }
    write_json(result, output_json)
    if report_markdown is not None:
        write_markdown_report(result, report_markdown)
    return result


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="LABEL=probe_result.json")
    parser.add_argument("--ranking", action="append", default=[], help="LABEL=ranking_result.json")
    parser.add_argument("--erasure", action="append", default=[], help="LABEL=erasure_result.json")
    parser.add_argument("--causal", action="append", default=[], help="LABEL=causal_result.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--report-md")
    parser.add_argument("--layer", type=int, default=28)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = build_report_card(
        input_paths=[parse_labeled_path(raw) for raw in args.input],
        output_json=Path(args.output),
        report_markdown=Path(args.report_md) if args.report_md else None,
        ranking_paths=[parse_labeled_path(raw) for raw in args.ranking],
        erasure_paths=[parse_labeled_path(raw) for raw in args.erasure],
        causal_paths=[parse_labeled_path(raw) for raw in args.causal],
        layer=args.layer,
    )
    if not args.quiet:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
