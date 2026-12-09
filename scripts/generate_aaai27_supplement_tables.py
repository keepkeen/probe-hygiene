"""Generate AAAI-27 supplementary tables from canonical result JSON files."""

from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, Union

MODEL_LABELS = {
    "qwen25_7b": "Qwen2.5-7B",
    "llama31_8b": "Llama-3.1-8B",
}

TEMPLATE_LABELS = {
    "claim_plain": "Plain",
    "fact_check": "Fact-check",
    "verification_question": "Verification",
    "original_claim_plain": "Orig./plain",
    "original_fact_check": "Orig./fact-check",
    "original_verification_question": "Orig./verification",
    "pv_direct": "Prefix/direct",
    "pv_fact_check": "Prefix/fact-check",
    "pv_formal": "Prefix/formal",
    "pv_verification": "Prefix/verification",
    "sv_answer": "Suffix/answer",
    "sv_binary": "Suffix/binary",
    "sv_question": "Suffix/question",
    "sv_verdict": "Suffix/verdict",
    "independent_concise": "Independent/concise",
    "independent_formal": "Independent/formal",
}

READOUT_LABELS = {
    "nested_readout_last_prompt_token": "Last prompt",
    "nested_readout_claim_final_token": "Claim final",
    "nested_readout_mean_claim": "Mean claim",
    "nested_readout_mean_prompt": "Mean prompt",
}

READOUT_ORDER = tuple(READOUT_LABELS)
RUN_LABELS = {
    "factorial": "Joint readout selection",
    "layer0": "Layer 0 input baseline",
    "claim_final_token": "Final-claim token",
    "last_prompt_token": "Last-prompt token",
    "mean_claim": "Mean-claim span",
    "mean_prompt": "Mean-prompt representation",
}

TableRow = Union[Sequence[str], str]


def read_json(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def latex_escape(value: Any) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(char, char) for char in text)


def number(value: Any, digits: int = 3, *, signed: bool = False) -> str:
    numeric = float(value)
    return f"{numeric:+.{digits}f}" if signed else f"{numeric:.{digits}f}"


def selection_label(value: str) -> str:
    labels = {
        "id": "ID-only",
        "id_selected": "ID-only",
        "mixed": "shift-aware",
        "mixed_selected": "shift-aware",
    }
    return labels.get(value, value.replace("_selected", ""))


def factorial_selection_label(value: str) -> str:
    label = selection_label(value)
    return "three-shift" if label == "shift-aware" else label


def percentage_points(value: Any, digits: int = 2, *, signed: bool = True) -> str:
    return number(100.0 * float(value), digits=digits, signed=signed)


def interval(values: Sequence[Any], *, signed: bool = False) -> str:
    low, high = values
    return f"[{number(low, signed=signed)}, {number(high, signed=signed)}]"


def p_value(value: Any) -> str:
    numeric = float(value)
    return r"$<.001$" if numeric < 0.001 else number(numeric)


def write_longtable(
    path: Path,
    *,
    caption: str,
    label: str,
    columns: str,
    header: Sequence[str],
    rows: Iterable[TableRow],
    font_size: str = r"\footnotesize",
) -> None:
    escaped_header = " & ".join(header)
    lines = [
        r"\begingroup",
        font_size,
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        f"\\begin{{longtable}}{{@{{}}{columns}@{{}}}}",
        f"\\caption{{{caption}}}\\label{{{label}}}\\\\",
        r"\toprule",
        escaped_header + r" \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        escaped_header + r" \\",
        r"\midrule",
        r"\endhead",
        r"\midrule",
        rf"\multicolumn{{{len(header)}}}{{r}}{{Continued on next page}} \\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    for row in rows:
        lines.append(row if isinstance(row, str) else " & ".join(row) + r" \\")
    lines.append(r"\end{longtable}")
    lines.append(r"\endgroup")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_table(
    path: Path,
    *,
    caption: str,
    label: str,
    columns: str,
    header: Sequence[str],
    rows: Iterable[TableRow],
    font_size: str = r"\small",
    tabcolsep: float = 4.5,
) -> None:
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        font_size,
        f"\\setlength{{\\tabcolsep}}{{{tabcolsep:g}pt}}",
        r"\renewcommand{\arraystretch}{1.08}",
        f"\\begin{{tabular}}{{@{{}}{columns}@{{}}}}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(row if isinstance(row, str) else " & ".join(row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_readout_pair_table(
    path: Path,
    *,
    caption: str,
    label: str,
    panels: Sequence[tuple[str, str]],
    data: Mapping[str, Any],
) -> None:
    lines = [
        r"\begin{center}",
        r"\begin{minipage}{\textwidth}",
        r"\centering",
        r"\refstepcounter{table}",
        f"\\label{{{label}}}",
        f"{{\\small Table~\\thetable: {caption}\\par}}",
        r"\vspace{0.55em}",
    ]
    for index, (panel_label, run_id) in enumerate(panels):
        if index:
            lines.append(r"\hfill")
        lines.extend(
            [
                r"\begin{minipage}[t]{0.495\textwidth}",
                r"\vspace{0pt}",
                r"\centering",
                r"\footnotesize",
                r"\setlength{\tabcolsep}{1.5pt}",
                r"\renewcommand{\arraystretch}{1.0}",
                f"\\textbf{{({chr(97 + index)}) {panel_label}}}\\\\[0.35em]",
                r"\begin{tabular}{@{}lrrrrl@{}}",
                r"\toprule",
                r"Template & ID & Three-shift & $\Delta$ & 95\% CI & Holm $p$ \\",
                r"\midrule",
            ]
        )
        for row in factorial_effect_rows(data, run_id=run_id):
            lines.append(row if isinstance(row, str) else " & ".join(row) + r" \\")
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{minipage}"])
    lines.extend([r"\end{minipage}", r"\end{center}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_readout_stacked_table(
    path: Path,
    *,
    caption: str,
    label: str,
    panels: Sequence[tuple[str, str]],
    data: Mapping[str, Any],
) -> None:
    lines = [
        r"\begin{center}",
        r"\begin{minipage}{\textwidth}",
        r"\centering",
        r"\refstepcounter{table}",
        f"\\label{{{label}}}",
        f"{{\\small Table~\\thetable: {caption}\\par}}",
        r"\vspace{0.55em}",
    ]
    for index, (panel_label, run_id) in enumerate(panels):
        if index:
            lines.append(r"\vspace{0.8em}")
        lines.extend(
            [
                r"\centering",
                r"\footnotesize",
                r"\setlength{\tabcolsep}{4.0pt}",
                r"\renewcommand{\arraystretch}{0.94}",
                f"\\textbf{{({chr(97 + index)}) {panel_label}}}\\\\[0.35em]",
                r"\begin{tabular}{@{}lrrrrl@{}}",
                r"\toprule",
                r"Template & ID & Three-shift & $\Delta$ & 95\% CI & Holm $p$ \\",
                r"\midrule",
            ]
        )
        for row in factorial_effect_rows(data, run_id=run_id):
            lines.append(row if isinstance(row, str) else " & ".join(row) + r" \\")
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\par"])
    lines.extend([r"\end{minipage}", r"\end{center}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_selection_panel_table(
    path: Path,
    *,
    caption: str,
    label: str,
    data: Mapping[str, Any],
) -> None:
    lines = [
        r"\begin{center}",
        r"\begin{minipage}{\textwidth}",
        r"\centering",
        r"\refstepcounter{table}",
        f"\\label{{{label}}}",
        f"{{\\small Table~\\thetable: {caption}\\par}}",
        r"\vspace{0.55em}",
    ]
    for index, model_id in enumerate(("llama31_8b", "qwen25_7b")):
        if index:
            lines.append(r"\hfill")
        lines.extend(
            [
                r"\begin{minipage}[t]{0.495\textwidth}",
                r"\vspace{0pt}",
                r"\centering",
                r"\scriptsize",
                r"\setlength{\tabcolsep}{1.5pt}",
                r"\renewcommand{\arraystretch}{0.98}",
                f"\\textbf{{({chr(97 + index)}) {MODEL_LABELS[model_id]}}}\\\\[0.35em]",
                r"\begin{tabular}{@{}llrlrl@{}}",
                r"\toprule",
                r"Select & Readout & Layer & Classifier & Reg. & Folds \\",
                r"\midrule",
            ]
        )
        for row in factorial_selection_rows(data, model_id=model_id):
            lines.append(row if isinstance(row, str) else " & ".join(row) + r" \\")
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{minipage}"])
    lines.extend([r"\end{minipage}", r"\end{center}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def nested_paired_rows(data: Mapping[str, Any]) -> list[list[str]]:
    rows = []
    for item in data["paired_comparisons"]:
        if item["run_id"] != "nested":
            continue
        rows.append(
            [
                MODEL_LABELS[item["model_id"]],
                TEMPLATE_LABELS[item["eval_template"]],
                str(item["paired_n"]),
                number(item["id_accuracy"]),
                number(item["mixed_accuracy"]),
                number(item["mixed_minus_id"], signed=True),
                interval(item["mixed_minus_id_paired_bootstrap_95"], signed=True),
                p_value(item["paired_exact_sign_p_holm"]),
            ]
        )
    return rows


def nested_absolute_rows(data: Mapping[str, Any]) -> list[list[str]]:
    rows = []
    for item in data["aggregate_metrics"]:
        if item["run_id"] != "nested":
            continue
        rows.append(
            [
                MODEL_LABELS[item["model_id"]],
                latex_escape(selection_label(item["selection_protocol"])),
                TEMPLATE_LABELS[item["eval_template"]],
                number(item["balanced_accuracy"]),
                number(item["auroc"]),
                number(item["auprc"]),
                number(item["false_positive_rate"]),
                number(item["false_negative_rate"]),
                number(item["prediction_label_tv"]),
            ]
        )
    return rows


def factorial_effect_rows(data: Mapping[str, Any], *, run_id: str | None = None) -> list[TableRow]:
    source = data["paired_comparisons"] if run_id is None else data["readout_paired_comparisons"]
    rows: list[TableRow] = []
    for model_id in ("llama31_8b", "qwen25_7b"):
        subset = [
            item
            for item in source
            if item["model_id"] == model_id and (run_id is None or item["run_id"] == run_id)
        ]
        if not subset:
            continue
        if rows:
            rows.append(r"\addlinespace[0.45em]")
        rows.append(rf"\multicolumn{{6}}{{l}}{{\textbf{{{MODEL_LABELS[model_id]}}}}} \\")
        if model_id == "llama31_8b" and run_id == "nested_readout_last_prompt_token":
            rows.append(
                r"\multicolumn{6}{l}{\emph{Environment-aware effects excluded by the "
                r"frozen solver-replay gate.}} \\"
            )
            continue
        for item in subset:
            rows.append(
                [
                    TEMPLATE_LABELS[item["eval_template"]],
                    number(item["id_accuracy"]),
                    number(item["mixed_accuracy"]),
                    number(item["mixed_minus_id"], signed=True),
                    interval(item["mixed_minus_id_paired_bootstrap_95"], signed=True),
                    p_value(item["paired_exact_sign_p_holm"]),
                ]
            )
    return rows


def construct_rows(data: Mapping[str, Any]) -> list[list[str]]:
    rows = []
    for item in data["incremental_comparisons"]:
        deltas = item["deltas"]
        cis = item["cluster_bootstrap_95"]
        rows.append(
            [
                MODEL_LABELS[item["model_id"]],
                latex_escape(selection_label(item["base_selection_protocol"])),
                TEMPLATE_LABELS[item["eval_template"]],
                number(deltas["balanced_accuracy"], signed=True),
                interval(cis["balanced_accuracy"], signed=True),
                number(deltas["auroc"], signed=True),
                interval(cis["auroc"], signed=True),
                number(deltas["brier"], signed=True),
            ]
        )
    return rows


def construct_rows_cr(data: Mapping[str, Any]) -> list[list[str]]:
    """Camera-ready nested stacker rows with absolute baseline endpoints."""
    rows = []
    for item in data["incremental_comparisons"]:
        deltas = item["deltas"]
        cis = item["cluster_bootstrap_95"]
        base = item["base_metrics"]
        rows.append(
            [
                MODEL_LABELS[item["model_id"]],
                latex_escape(selection_label(item["base_selection_protocol"])),
                TEMPLATE_LABELS[item["eval_template"]],
                number(base["balanced_accuracy"]),
                number(deltas["balanced_accuracy"], signed=True),
                interval(cis["balanced_accuracy"], signed=True),
                number(base["auroc"]),
                number(deltas["auroc"], signed=True),
                interval(cis["auroc"], signed=True),
            ]
        )
    return rows


def correctness_shift_rows(data: Mapping[str, Any]) -> list[list[str]]:
    metrics = {
        (
            item["model_id"],
            item["selection_protocol"],
            item["environment_role"],
            item["method"],
        ): item
        for item in data["aggregate_metrics"]
    }
    rows = []
    for item in data["incremental_comparisons"]:
        if item["environment_role"] != "shift_test":
            continue
        key = (
            item["model_id"],
            item["selection_protocol"],
            item["environment_role"],
        )
        base = metrics[(*key, item["base_method"])]
        full = metrics[(*key, item["full_method"])]
        deltas = item["deltas"]
        cis = item["page_component_bootstrap_95"]
        rows.append(
            [
                MODEL_LABELS[item["model_id"]],
                latex_escape(
                    {
                        "id_selected": "ID-only",
                        "mixed_selected": "ID+shift mean",
                        "shift_selected": "shift-only",
                    }[item["selection_protocol"]]
                ),
                number(base["correctness_prevalence"]),
                number(base["balanced_accuracy"]),
                number(full["balanced_accuracy"]),
                number(deltas["balanced_accuracy"], signed=True)
                + " "
                + interval(cis["balanced_accuracy"], signed=True),
                number(base["auroc"]),
                number(full["auroc"]),
                number(deltas["auroc"], signed=True) + " " + interval(cis["auroc"], signed=True),
            ]
        )
    return rows


def readout_stability_rows(data: Mapping[str, Any]) -> list[list[str]]:
    rows = []
    readout_labels = {
        "last_prompt_token": "Last prompt",
        "claim_final_token": "Claim final",
        "mean_claim": "Mean claim",
        "mean_prompt": "Mean prompt",
    }
    for item in data["factorial_readouts"]:
        failures = item["solver_gate_failure_count_by_protocol"]
        rows.append(
            [
                MODEL_LABELS[item["model_id"]],
                readout_labels[item["readout"]],
                str(item["test_only_template_count"]),
                percentage_points(item["mean_absolute_mixed_minus_id_delta"]),
                percentage_points(item["worst_template_delta"]),
                str(failures["id_selected"]),
                str(failures["mixed_selected"]),
            ]
        )
    return rows


def factorial_selection_summary_rows(data: Mapping[str, Any], *, model_id: str) -> list[list[str]]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = collections.defaultdict(list)
    for item in data["nested_selection_frequencies"]:
        if item["model_id"] != model_id:
            continue
        run = str(item["run_id"]).replace("nested_readout_", "").replace("nested_", "")
        grouped[(run, item["selection_protocol"])].append(item)

    run_order = (
        "factorial",
        "layer0",
        "claim_final_token",
        "last_prompt_token",
        "mean_claim",
        "mean_prompt",
    )
    rows = []
    for run in run_order:
        for protocol in ("id_selected", "mixed_selected"):
            items = grouped.get((run, protocol), [])
            if not items:
                continue

            def config_label(item: Mapping[str, Any]) -> str:
                config = item["config"]
                representation = f"nested_readout_{item['representation']}"
                reg = (
                    f"alpha={config['alpha']:g}"
                    if config["classifier"] == "ridge"
                    else f"C={config['C']:g}"
                )
                return (
                    f"{READOUT_LABELS[representation]}, "
                    f"L{item['layer']} {config['classifier']} {reg}"
                )

            counts = collections.Counter()
            for item in items:
                counts[config_label(item)] += int(item["fold_count"])
            top_label, top_count = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[0]
            rows.append(
                [
                    RUN_LABELS[run],
                    factorial_selection_label(protocol),
                    latex_escape(top_label),
                    f"{top_count}/5",
                    str(len(counts)),
                ]
            )
    return rows


def selection_rows(data: Mapping[str, Any]) -> list[list[str]]:
    rows = []
    for item in data["nested_selection_frequencies"]:
        config = item["config"]
        if config["classifier"] == "ridge":
            regularization = f"alpha={config['alpha']:g}"
        else:
            regularization = f"C={config['C']:g}"
        rows.append(
            [
                MODEL_LABELS[item["model_id"]],
                latex_escape(selection_label(item["selection_protocol"])),
                str(item["layer"]),
                latex_escape(config["classifier"]),
                latex_escape(regularization),
                str(item["fold_count"]),
            ]
        )
    return rows


def factorial_selection_rows(data: Mapping[str, Any], *, model_id: str) -> list[TableRow]:
    rows: list[TableRow] = []
    run_order = (
        "factorial",
        "layer0",
        "claim_final_token",
        "last_prompt_token",
        "mean_claim",
        "mean_prompt",
    )
    for run in run_order:
        subset = []
        for item in data["nested_selection_frequencies"]:
            normalized_run = (
                str(item["run_id"]).replace("nested_readout_", "").replace("nested_", "")
            )
            if item["model_id"] == model_id and normalized_run == run:
                subset.append(item)
        if not subset:
            continue
        if rows:
            rows.append(r"\addlinespace[0.35em]")
        suffix = (
            r"; three-shift effects excluded"
            if model_id == "llama31_8b" and run == "last_prompt_token"
            else ""
        )
        rows.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{RUN_LABELS[run]}{suffix}}}}} \\")
        for item in subset:
            config = item["config"]
            if config["classifier"] == "ridge":
                regularization = f"alpha={config['alpha']:g}"
            else:
                regularization = f"C={config['C']:g}"
            rows.append(
                [
                    latex_escape(factorial_selection_label(item["selection_protocol"])),
                    READOUT_LABELS[f"nested_readout_{item['representation']}"],
                    str(item["layer"]),
                    latex_escape(config["classifier"]),
                    latex_escape(regularization),
                    str(item["fold_count"]),
                ]
            )
    return rows


def controlled_rows(data: Mapping[str, Any]) -> list[list[str]]:
    benchmark_labels = {
        "Reasoning E44": "Reasoning",
        "TruthfulQA two-template": "TruthfulQA",
        "FEVER neutral-template": "FEVER",
    }
    model_labels = {
        "Qwen2.5-1.5B": "Qwen 1.5B",
        "Qwen2.5-3B": "Qwen 3B",
        "Qwen2.5-7B": "Qwen 7B",
        "Llama-3.1-8B": "Llama 8B",
        "Phi-3.5-mini": "Phi mini",
    }
    rows = []
    for item in data["rows"]:
        rows.append(
            [
                latex_escape(benchmark_labels.get(item["benchmark"], item["benchmark"])),
                latex_escape(model_labels.get(item["model"], item["model"])),
                str(item["num_rows"]),
                number(item["naive_row_random_accuracy"]),
                number(item["grouped_random_accuracy"]),
                number(item["confounded_id_accuracy"]),
                number(item["counterfactual_accuracy"]),
                number(item["shuffle_counterfactual_accuracy"]),
            ]
        )
    return rows


def repeated_nested_rows(data: Mapping[str, Any]) -> list[list[str]]:
    model_labels = {"qwen25_7b": "Qwen", "llama31_8b": "Llama"}
    template_labels = {
        "claim_plain": "ID",
        "fact_check": "Dev shift",
        "verification_question": "Unseen shift",
    }
    rows: list[list[str]] = []
    summaries = sorted(
        data["mixed_minus_id_summaries"],
        key=lambda item: (
            model_labels[item["model_id"]],
            tuple(template_labels).index(item["eval_template"]),
        ),
    )
    for item in summaries:
        wins = item["protocol_win_rate"]["mixed_selected"] * item["repeat_count"]
        rows.append(
            [
                model_labels[item["model_id"]],
                template_labels[item["eval_template"]],
                percentage_points(item["mean"]),
                percentage_points(item["median"]),
                percentage_points(item["min"]),
                percentage_points(item["max"]),
                f"{round(wins):d}/{item['repeat_count']}",
            ]
        )
    return rows


def template_human_review_rows(data: Mapping[str, Any]) -> list[list[str]]:
    metrics = data["template_metrics"]
    ambiguous_id = "original_verification_question"

    def summarize(template_ids: Sequence[str]) -> list[str]:
        total = sum(metrics[item]["num_pooled_ratings"] for item in template_ids)

        def pooled(field: str) -> str:
            value = (
                sum(
                    metrics[item][field] * metrics[item]["num_pooled_ratings"]
                    for item in template_ids
                )
                / total
            )
            return number(value)

        return [
            str(total),
            pooled("semantic_strict_pass_rate"),
            pooled("label_preservation_yes_rate"),
            pooled("task_intent_yes_rate"),
            pooled("output_mapping_yes_rate"),
        ]

    other_ids = sorted(set(metrics) - {ambiguous_id})
    all_ids = sorted(metrics)
    return [
        ["All 13 templates", *summarize(all_ids)],
        ["Verification question", *summarize([ambiguous_id])],
        ["Other 12 templates", *summarize(other_ids)],
    ]


def generate(root: Path, output_dir: Path) -> None:
    results = root / "artifacts" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    nested = read_json(results / "phase38_fever_nested_selection_v2.json")
    page = read_json(results / "phase38_fever_page_nested_selection_v2.json")
    factorial = read_json(results / "phase38_fever_factorial_audit.json")
    camera_ready = os.environ.get("PROBE_CAMERA_READY", "1") == "1"
    if camera_ready:
        joint = read_json(results / "cr_fever_joint_output_stacker_nested_v1.json")
        joint_v2 = read_json(results / "cr_fever_joint_output_stacker_nested_v2.json")
    else:
        joint = read_json(results / "phase39_fever_joint_output_stacker_v1.json")
        joint_v2 = read_json(results / "phase39_fever_joint_output_stacker_v2.json")
    correctness = read_json(results / "phase39_fever_evidence_correctness_nested_v1.json")
    controlled = read_json(results / "phase21_grouped_split_report_card.json")
    repeated_nested = read_json(results / "phase40_fever_repeated_nested_selection_v1.json")
    template_human_review = read_json(results / "phase39_fever_template_human_review_v2.json")
    reviewer_posthoc = read_json(results / "phase40_fever_reviewer_posthoc_audit_v1.json")

    write_table(
        output_dir / "controlled_results.tex",
        caption="Complete layer-28 controlled split progression used by the headline overview.",
        label="tab:supp-controlled",
        columns="llrrrrrr",
        header=("Benchmark", "Model", "$n$", "Row", "Grouped", "Matched", "Shifted", "Shuffle"),
        rows=controlled_rows(controlled),
    )
    write_table(
        output_dir / "repeated_nested_selection.tex",
        caption=(
            "Shift-aware-minus-ID accuracy across five frozen evidence-page-component "
            "assignments, in percentage points. The empirical summaries are descriptive "
            "algorithm-level split-sensitivity diagnostics, not confidence intervals."
        ),
        label="tab:supp-repeated-nested",
        columns="llrrrrr",
        header=("Model", "Environment", "Mean", "Median", "Min", "Max", "Shift wins"),
        rows=repeated_nested_rows(repeated_nested),
    )
    write_table(
        output_dir / "template_human_review.tex",
        caption=(
            "Blind review of 20 items per template after applying the clarified mapping "
            "rule: mapping is preserved whenever true/false remain valid answers with "
            "FEVER-consistent polarity, even if yes/no are also natural responses."
        ),
        label="tab:supp-template-human-review",
        columns="lrrrrr",
        header=(
            "Scope",
            "Ratings",
            "Semantic pass",
            "Label yes",
            "Intent yes",
            "Mapping yes",
        ),
        rows=template_human_review_rows(template_human_review),
        font_size=r"\footnotesize",
        tabcolsep=3.5,
    )

    for stem, data, scope in [
        ("nested_random", nested, "semantic-group folds"),
        ("nested_page", page, "evidence-page-component folds"),
    ]:
        write_table(
            output_dir / f"{stem}_paired.tex",
            caption=f"Paired nested-selection effects under {scope}.",
            label=f"tab:supp-{stem}-paired",
            columns="lllrrrrl",
            header=(
                "Model",
                "Environment",
                "$n$",
                "ID",
                "Shift-aware",
                "$\\Delta$",
                "95\\% CI",
                "Holm $p$",
            ),
            rows=nested_paired_rows(data),
        )
        write_table(
            output_dir / f"{stem}_absolute.tex",
            caption=f"Absolute nested out-of-fold metrics under {scope}.",
            label=f"tab:supp-{stem}-absolute",
            columns="lllrrrrrr",
            header=(
                "Model",
                "Select",
                "Environment",
                "BAcc",
                "AUROC",
                "AUPRC",
                "FPR",
                "FNR",
                "Prior-TV",
            ),
            rows=nested_absolute_rows(data),
        )

    write_table(
        output_dir / "nested_selection_frequencies.tex",
        caption="Configurations selected across the five semantic-group outer folds.",
        label="tab:supp-selection-frequency",
        columns="llrlll",
        header=("Model", "Select", "Layer", "Classifier", "Regularization", "Folds"),
        rows=selection_rows(nested),
    )
    write_table(
        output_dir / "factorial_joint.tex",
        caption="Joint 13-template factorial effects. Readout is selected inside each outer fold.",
        label="tab:supp-factorial-joint",
        columns="lrrrrl",
        header=("Template", "ID", "Three-shift", "$\\Delta$", "95\\% CI", "Holm $p$"),
        rows=factorial_effect_rows(factorial),
    )
    write_readout_pair_table(
        output_dir / "factorial_readout_token_pair.tex",
        caption=(
            "Token-readout constrained effects across all 13 templates: "
            "(a) last-prompt token and (b) final-claim token."
        ),
        label="tab:supp-factorial-readout-token-pair",
        panels=(
            ("Last-prompt token", "nested_readout_last_prompt_token"),
            ("Final-claim token", "nested_readout_claim_final_token"),
        ),
        data=factorial,
    )
    write_readout_stacked_table(
        output_dir / "factorial_readout_mean_pair.tex",
        caption=(
            "Mean-readout constrained effects across all 13 templates: "
            "(a) mean-claim span and (b) mean-prompt representation."
        ),
        label="tab:supp-factorial-readout-mean-pair",
        panels=(
            ("Mean-claim span", "nested_readout_mean_claim"),
            ("Mean-prompt representation", "nested_readout_mean_prompt"),
        ),
        data=factorial,
    )
    write_selection_panel_table(
        output_dir / "factorial_selection_frequencies.tex",
        caption=(
            "Complete factorial selected-configuration frequencies. Counts sum to five "
            "within each model, run, and selection protocol."
        ),
        label="tab:supp-factorial-selection",
        data=factorial,
    )
    write_table(
        output_dir / "factorial_readout_summary.tex",
        caption=(
            "Readout-level three-shift-versus-ID summary across the nine test-only "
            "templates. Effects are descriptive post-hoc aggregates of the frozen "
            "factorial; the Llama last-prompt three-shift run has one solver-gate failure."
        ),
        label="tab:supp-factorial-readout-summary",
        columns="lllrrrr",
        header=(
            "Model",
            "Readout",
            "Templates",
            "Mean $|\\Delta|$ (pp)",
            "Most adverse $\\Delta$ (pp)",
            "ID fail",
            "Shift fail",
        ),
        rows=readout_stability_rows(reviewer_posthoc),
        font_size=r"\small",
        tabcolsep=3.5,
    )
    for model_id in ("llama31_8b", "qwen25_7b"):
        write_table(
            output_dir / f"factorial_selection_summary_{model_id}.tex",
            caption=(
                f"Dominant selected configurations for {MODEL_LABELS[model_id]}. "
                "Full fold-level frequencies remain in the machine-readable result."
            ),
            label=f"tab:supp-factorial-selection-{model_id}",
            columns="llL{0.39\\textwidth}rr",
            header=("Run", "Protocol", "Most frequent configuration", "Folds", "Unique"),
            rows=factorial_selection_summary_rows(factorial, model_id=model_id),
            font_size=r"\footnotesize",
            tabcolsep=3.0,
        )
    if camera_ready:
        cr_header = (
            "Model",
            "Select",
            "Environment",
            "Base BAcc",
            "$\\Delta$BAcc",
            "95\\% CI",
            "Base AUROC",
            "$\\Delta$AUROC",
            "95\\% CI",
        )
        nested_note = (
            " Fully nested: for each outer test fold, configuration selection, base-model "
            "fitting, and meta-classifier fitting and calibration use only the other four "
            "folds; meta-training features come from an inner cross-fit inside those folds; "
            "the meta-classifier is fit on the ID prompt only and applied unchanged to all "
            "prompts. Base is the text-plus-output system; $\\Delta$ adds the selected "
            "activation score. Intervals resample evidence-page components."
        )
        write_table(
            output_dir / "construct_increment.tex",
            caption=(
                "Activation increment over the text, metadata, and same-model "
                "output-margin baseline (V1)." + nested_note
            ),
            label="tab:supp-construct-increment",
            columns="lllrrrrrr",
            header=cr_header,
            rows=construct_rows_cr(joint),
        )
        write_table(
            output_dir / "construct_increment_v2.tex",
            caption=(
                "Activation increment over the stronger text and full-output baseline (V2), "
                "which adds restricted and full-vocabulary entropy, prompt mean NLL, and "
                "top-1 log probability." + nested_note
            ),
            label="tab:supp-construct-increment-v2",
            columns="lllrrrrrr",
            header=cr_header,
            rows=construct_rows_cr(joint_v2),
        )
    else:
        write_table(
            output_dir / "construct_increment.tex",
            caption=(
                "Activation increment over the cross-fitted text, metadata, and same-model "
                "output-margin baseline (V1)."
            ),
            label="tab:supp-construct-increment",
            columns="lllrrrrr",
            header=(
                "Model",
                "Select",
                "Environment",
                "$\\Delta$BAcc",
                "95\\% CI",
                "$\\Delta$AUROC",
                "95\\% CI",
                "$\\Delta$Brier",
            ),
            rows=construct_rows(joint),
        )
        write_table(
            output_dir / "construct_increment_v2.tex",
            caption=(
                "Activation increment over the stronger cross-fitted text and full-output "
                "baseline (V2), which adds restricted and full-vocabulary entropy, prompt "
                "mean NLL, and top-1 log probability."
            ),
            label="tab:supp-construct-increment-v2",
            columns="lllrrrrr",
            header=(
                "Model",
                "Select",
                "Environment",
                "$\\Delta$BAcc",
                "95\\% CI",
                "$\\Delta$AUROC",
                "95\\% CI",
                "$\\Delta$Brier",
            ),
            rows=construct_rows(joint_v2),
        )
    write_table(
        output_dir / "evidence_correctness_shift_test.tex",
        caption=(
            "Evidence-present strict-answer correctness on the untouched question-style "
            "shift. Base is cross-fitted text plus output confidence; +A adds the selected "
            "activation score. Intervals are page-component cluster bootstraps for the "
            "paired increment."
        ),
        label="tab:supp-evidence-correctness",
        columns="llrrrrrrr",
        header=(
            "Model",
            "Select",
            "Prev.",
            "BAcc base",
            "BAcc +A",
            "$\\Delta$BAcc [95\\%]",
            "AUROC base",
            "AUROC +A",
            "$\\Delta$AUROC [95\\%]",
        ),
        rows=correctness_shift_rows(correctness),
        font_size=r"\scriptsize",
        tabcolsep=1.8,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    output_dir = args.output_dir or root / "paper" / "generated"
    generate(root, output_dir)
    print(output_dir)


if __name__ == "__main__":
    main()
