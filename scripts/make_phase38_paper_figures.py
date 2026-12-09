"""Generate the Phase 38 paper figures from canonical result JSON files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "artifacts" / "results"
import os

OUTPUT = Path(os.environ.get("PROBE_PAPER_DIR", str(ROOT / "paper"))) / "figures"
# Camera-ready: page-component clustered intervals replace item-level ones in the forest plot.
CLUSTER_INTERVALS = RESULTS / "cr_fever_selection_cluster_intervals_v1.json"
USE_CLUSTER_INTERVALS = os.environ.get("PROBE_CLUSTER_INTERVALS", "1") == "1"
# Camera-ready: full-text-width layout (placed at \textwidth = 7.0 in; canvas widened so that the
# effective font size matches the earlier 0.66\textwidth placement while using the full width).
WIDE = os.environ.get("PROBE_WIDE_FIGURES", "1") == "1"

COLORS = {
    "qwen25_15b": "#74ADD1",
    "qwen25_3b": "#2F83B7",
    "qwen25_7b": "#005A91",
    "llama31_8b": "#B74B00",
    "phi35_mini": "#0B7655",
    "last_prompt_token": "#9C3B00",
    "claim_final_token": "#0072B2",
    "mean_claim": "#006F50",
    "mean_prompt": "#7A5195",
    "grid": "#D1D5DB",
    "text": "#202124",
    "muted": "#505862",
}

MODEL_LABELS = {
    "Qwen2.5-1.5B": "Qwen 1.5B",
    "Qwen2.5-3B": "Qwen 3B",
    "Qwen2.5-7B": "Qwen 7B",
    "Llama-3.1-8B": "Llama 8B",
    "Phi-3.5-mini": "Phi 3.5B",
}

MODEL_IDS = {
    "Qwen2.5-1.5B": "qwen25_15b",
    "Qwen2.5-3B": "qwen25_3b",
    "Qwen2.5-7B": "qwen25_7b",
    "Llama-3.1-8B": "llama31_8b",
    "Phi-3.5-mini": "phi35_mini",
}

READOUT_RUNS = {
    "last_prompt_token": "nested_readout_last_prompt_token",
    "claim_final_token": "nested_readout_claim_final_token",
    "mean_claim": "nested_readout_mean_claim",
    "mean_prompt": "nested_readout_mean_prompt",
}

READOUT_LABELS = {
    "last_prompt_token": "Last prompt",
    "claim_final_token": "Claim final",
    "mean_claim": "Claim mean",
    "mean_prompt": "Prompt mean",
}

TEMPLATE_ORDER = [
    "original_claim_plain",
    "original_fact_check",
    "original_verification_question",
    "pv_direct",
    "pv_fact_check",
    "pv_formal",
    "pv_verification",
    "sv_answer",
    "sv_binary",
    "sv_question",
    "sv_verdict",
    "independent_concise",
    "independent_formal",
]

TEMPLATE_LABELS = {
    "original_claim_plain": "Original / plain",
    "original_fact_check": "Original / fact check",
    "original_verification_question": "Original / verification",
    "pv_direct": "Prefix-var. / direct",
    "pv_fact_check": "Prefix-var. / fact check",
    "pv_formal": "Prefix-var. / formal",
    "pv_verification": "Prefix-var. / verification",
    "sv_answer": "Suffix-var. / answer",
    "sv_binary": "Suffix-var. / binary",
    "sv_question": "Suffix-var. / question",
    "sv_verdict": "Suffix-var. / verdict",
    "independent_concise": "Independent / concise",
    "independent_formal": "Independent / formal",
}


def read_json(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIX Two Text", "DejaVu Serif"],
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 9.0,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.25,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


# Main-paper figures are placed at ~0.59-0.60 \textwidth (about 4.1 in) while being
# authored at 7.15 in, so fonts must be ~1.4x larger than the supplement figures to
# render at >=7 pt effective size in the compiled paper.
MAIN_FIGURE_RC = {
    "font.size": 12.6,
    "axes.titlesize": 13.4,
    "axes.labelsize": 12.6,
    "xtick.labelsize": 12.6,
    "ytick.labelsize": 12.6,
    "legend.fontsize": 12.6,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.7,
}


def finish_figure(fig: plt.Figure, name: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(OUTPUT / f"{name}{suffix}", bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def clean_axis(ax: plt.Axes, *, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=COLORS["grid"], linewidth=0.45, alpha=0.8)
    ax.set_axisbelow(True)


def plot_selection_forest() -> None:
    semantic_data = read_json(RESULTS / "phase38_fever_nested_selection_v2.json")
    page_data = read_json(RESULTS / "phase38_fever_page_nested_selection_v2.json")
    inner4_data = read_json(
        RESULTS / "phase57_fever_page_inner4cv_selection_v1.json"
    )
    repeated = read_json(RESULTS / "phase40_fever_repeated_nested_selection_v1.json")
    inner_repeated = read_json(
        RESULTS / "phase58_fever_repeated_inner4_selection_v1.json"
    )
    semantic_comparisons = {
        (row["model_id"], row["run_id"], row["eval_template"]): row
        for row in semantic_data["paired_comparisons"]
    }
    page_comparisons = {
        (row["model_id"], row["run_id"], row["eval_template"]): row
        for row in page_data["paired_comparisons"]
    }
    inner4_comparisons = {
        (row["model_id"], row["run_id"], row["eval_template"]): row
        for row in inner4_data["paired_comparisons"]
    }
    row_specs = [
        (
            semantic_comparisons,
            "llama31_8b",
            "current_split",
            "verification_question",
            "Original split · test",
            7.25,
            "o",
        ),
        (
            page_comparisons,
            "llama31_8b",
            "nested",
            "verification_question",
            "Single inner · test",
            6.35,
            "D",
        ),
        (
            inner4_comparisons,
            "llama31_8b",
            "nested",
            "verification_question",
            "Inner 4-fold · test",
            5.45,
            "s",
        ),
        (
            page_comparisons,
            "llama31_8b",
            "nested",
            "fact_check",
            "Single inner · dev",
            4.55,
            "D",
        ),
        (
            inner4_comparisons,
            "llama31_8b",
            "nested",
            "fact_check",
            "Inner 4-fold · dev",
            3.65,
            "s",
        ),
        (
            page_comparisons,
            "qwen25_7b",
            "nested",
            "verification_question",
            "Single inner · test",
            1.75,
            "D",
        ),
        (
            inner4_comparisons,
            "qwen25_7b",
            "nested",
            "verification_question",
            "Inner 4-fold · test",
            0.85,
            "s",
        ),
    ]

    fig, (ax, repeat_ax) = plt.subplots(
        1,
        2,
        figsize=(10.6, 2.75) if WIDE else (7.15, 3.02),
        gridspec_kw={"width_ratios": (1.66, 0.92)},
    )
    source_of = {
        id(semantic_comparisons): "semantic_v2",
        id(page_comparisons): "page_single_inner",
        id(inner4_comparisons): "page_inner4",
    }
    cluster = {}
    if USE_CLUSTER_INTERVALS:
        for item in read_json(CLUSTER_INTERVALS)["comparisons"]:
            cluster[
                (item["source"], item["model_id"], item["run_id"], item["eval_template"])
            ] = item
    ax.axhspan(3.25, 7.65, color="#FFF7F1", zorder=0)
    ax.axhspan(0.45, 2.15, color="#F2F8FC", zorder=0)
    for comparisons, model_id, run_id, template, _label, y, marker in row_specs:
        row = comparisons[(model_id, run_id, template)]
        value = 100.0 * float(row["mixed_minus_id"])
        low, high = [100.0 * float(v) for v in row["mixed_minus_id_paired_bootstrap_95"]]
        if USE_CLUSTER_INTERVALS:
            item = cluster[(source_of[id(comparisons)], model_id, run_id, template)]
            if abs(100.0 * float(item["mixed_minus_id"]) - value) > 1e-6:
                raise ValueError(f"Cluster/point mismatch for {model_id} {run_id} {template}")
            low, high = [100.0 * float(v) for v in item["component_bootstrap_95"]]
        color = COLORS[model_id]
        nested = run_id == "nested"
        ax.errorbar(
            value,
            y,
            xerr=[[value - low], [high - value]],
            fmt=marker,
            markersize=5.6,
            markerfacecolor="white" if nested else color,
            markeredgecolor=color,
            markeredgewidth=1.4 if nested else 0.7,
            color=color,
            capsize=0,
            linewidth=1.9 if nested else 1.45,
            zorder=3,
        )
        label_x = high + 0.28
        ax.text(
            label_x,
            y,
            f"{value:+.1f}",
            ha="left",
            va="center",
            color=color,
            fontsize=12.6,
            fontweight="normal",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.9, "alpha": 0.88},
            zorder=4,
        )

    ax.axvline(0.0, color="#4B5563", linewidth=1.1, zorder=1)
    ax.axhline(2.7, color="#AEB6BF", linewidth=0.9)
    page_llama_test = 100.0 * float(
        page_comparisons[("llama31_8b", "nested", "verification_question")][
            "mixed_minus_id"
        ]
    )
    inner4_llama_test = 100.0 * float(
        inner4_comparisons[("llama31_8b", "nested", "verification_question")][
            "mixed_minus_id"
        ]
    )
    ax.text(
        6.8,
        2.62,
        f"same outer folds:\n{page_llama_test:+.1f} to {inner4_llama_test:+.1f} pp",
        ha="center",
        va="center",
        color=COLORS["llama31_8b"],
        fontsize=10.6,
        fontweight="normal",
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.92,
        },
        zorder=5,
    )
    ax.set_yticks([row[5] for row in row_specs])
    ax.set_yticklabels([row[4] for row in row_specs])
    ax.set_xlim(-6.7, 13.1)
    ax.set_ylim(0.35, 7.75)
    ax.set_title(
        "A  Same folds, different inner rules",
        loc="left",
        pad=7,
        fontweight="bold",
        fontsize=13.4,
    )
    ax.text(
        -6.35,
        7.38,
        "Llama-3.1-8B",
        color=COLORS["llama31_8b"],
        fontsize=12.9,
        fontweight="bold",
    )
    ax.text(
        -6.35,
        2.02,
        "Qwen2.5-7B",
        color=COLORS["qwen25_7b"],
        fontsize=12.9,
        fontweight="bold",
    )
    clean_axis(ax)

    single_unseen = {
        row["model_id"]: row
        for row in repeated["mixed_minus_id_summaries"]
        if row["eval_template"] == "verification_question"
    }
    inner_unseen = {
        row["model_id"]: row
        for row in inner_repeated["mixed_minus_id_summaries"]
        if row["eval_template"] == "verification_question"
    }
    repeat_rows = [
        ("llama31_8b", "single inner", single_unseen["llama31_8b"], 3.05, "o"),
        ("llama31_8b", "inner 4-fold", inner_unseen["llama31_8b"], 2.35, "s"),
        ("qwen25_7b", "single inner", single_unseen["qwen25_7b"], 1.10, "o"),
        ("qwen25_7b", "inner 4-fold", inner_unseen["qwen25_7b"], 0.40, "s"),
    ]
    repeat_ax.axhspan(2.03, 3.62, color="#FFF7F1", zorder=0)
    repeat_ax.axhspan(0.08, 1.42, color="#F2F8FC", zorder=0)
    jitter = np.linspace(-0.10, 0.10, 5)
    for model_id, _selector, summary, y, marker in repeat_rows:
        points = summary.get("mixed_minus_id_by_repeat", summary.get("by_assignment"))
        if int(summary["repeat_count"]) != 5 or len(points) != 5:
            raise ValueError(f"Expected exactly five repeated assignments for {model_id}")
        color = COLORS[model_id]
        value_key = "value" if "value" in points[0] else "mixed_minus_id"
        values = np.array([100.0 * float(point[value_key]) for point in points])
        repeat_ax.scatter(
            values,
            y + jitter,
            s=48,
            marker=marker,
            facecolor=color if marker == "o" else "white",
            edgecolor="white" if marker == "o" else color,
            linewidth=0.7 if marker == "o" else 1.45,
            zorder=3,
        )
        mean = 100.0 * float(summary["mean"])
        minimum = 100.0 * float(summary["min"])
        maximum = 100.0 * float(summary["max"])
        repeat_ax.plot(
            [minimum, maximum],
            [y, y],
            color=color,
            linewidth=1.9,
            linestyle=(0, (3, 2)),
            alpha=0.72,
            zorder=2,
        )
        repeat_ax.scatter(
            mean,
            y,
            s=78,
            marker="D",
            facecolor="white",
            edgecolor=color,
            linewidth=2.1,
            zorder=4,
        )
        repeat_ax.text(
            mean,
            y + 0.21,
            f"{mean:+.1f}",
            ha="center",
            va="bottom",
            color=color,
            fontsize=11.8,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7, "alpha": 0.88},
            zorder=5,
        )

    repeat_ax.axvline(0.0, color="#4B5563", linewidth=1.1, zorder=1)
    repeat_ax.set_yticks([row[3] for row in repeat_rows])
    repeat_ax.set_yticklabels(
        ["Llama · single", "Llama · inner-4", "Qwen · single", "Qwen · inner-4"]
    )
    repeat_ax.set_xlim(-6.9, 2.8)
    repeat_ax.set_ylim(0.02, 3.85)
    repeat_ax.set_title(
        "B  Frozen assignments × inner rule",
        loc="left",
        pad=7,
        fontweight="bold",
        fontsize=13.4,
    )
    repeat_ax.tick_params(axis="y", length=0)
    clean_axis(repeat_ax)

    fig.supxlabel(
        "One-shift - ID-only accuracy (percentage points)",
        x=0.56 if WIDE else 0.57,
        y=-0.01 if WIDE else 0.03,
    )
    if WIDE:
        fig.subplots_adjust(left=0.125, right=0.995, top=0.84, bottom=0.19, wspace=0.30)
    else:
        fig.subplots_adjust(left=0.18, right=0.99, top=0.80, bottom=0.20, wspace=0.52)
    finish_figure(fig, "fig_phase38_selection_forest")


def plot_split_progression() -> None:
    data = read_json(RESULTS / "phase21_grouped_split_report_card.json")
    benchmark_order = ["Reasoning E44", "TruthfulQA two-template", "FEVER neutral-template"]
    stage_keys = [
        "naive_row_random_accuracy",
        "grouped_random_accuracy",
        "confounded_id_accuracy",
        "counterfactual_accuracy",
    ]
    stage_labels = ["Row-\nrandom", "Grouped", "Matched\nID", "Shifted"]
    marker_by_model = {
        "Qwen2.5-1.5B": "o",
        "Qwen2.5-3B": "s",
        "Qwen2.5-7B": "D",
        "Llama-3.1-8B": "^",
        "Phi-3.5-mini": "P",
    }
    linestyle_by_model = {
        "Qwen2.5-1.5B": "-",
        "Qwen2.5-3B": "--",
        "Qwen2.5-7B": "-.",
        "Llama-3.1-8B": "-",
        "Phi-3.5-mini": ":",
    }

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 2.05) if WIDE else (7.15, 2.42), sharey=True)
    for panel, (ax, benchmark) in zip("ABC", zip(axes, benchmark_order)):
        ax.axvspan(0.5, 1.5, color="#F6F7F9", zorder=0)
        ax.axvspan(2.5, 3.12, color="#F6F7F9", zorder=0)
        rows = [row for row in data["rows"] if row["benchmark"] == benchmark]
        for row in rows:
            model = row["model"]
            model_id = MODEL_IDS[model]
            values = [float(row[key]) for key in stage_keys]
            ax.plot(
                range(4),
                values,
                color=COLORS[model_id],
                marker=marker_by_model[model],
                linestyle=linestyle_by_model[model],
                linewidth=1.9,
                markersize=6.6,
                markeredgecolor="white",
                markeredgewidth=0.8,
                alpha=0.98,
                zorder=3,
            )
        chance = 0.2 if benchmark.startswith("Reasoning") else 0.5
        ax.axhline(chance, color="#69727D", linestyle=(0, (3, 2)), linewidth=1.0, zorder=1)
        ax.text(
            0.08,
            chance + 0.025,
            "chance",
            ha="left",
            va="bottom",
            fontsize=10.8,
            color=COLORS["muted"],
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.35, "alpha": 0.86},
        )
        if benchmark.startswith("Reasoning"):
            title = "Reasoning"
        elif benchmark.startswith("TruthfulQA"):
            title = "TruthfulQA"
        else:
            title = "FEVER"
        ax.set_title(f"{panel}  {title}", loc="left", pad=4, fontweight="bold")
        ax.set_xticks(range(4))
        ax.set_xticklabels(stage_labels, fontsize=11.5)
        ax.set_xlim(-0.12, 3.12)
        ax.set_ylim(-0.03, 1.03)
        clean_axis(ax, grid_axis="y")
        ax.tick_params(direction="out", length=4.0, width=0.9)
    axes[0].set_ylabel("Accuracy")

    model_order = [
        "Qwen2.5-1.5B",
        "Qwen2.5-3B",
        "Qwen2.5-7B",
        "Llama-3.1-8B",
        "Phi-3.5-mini",
    ]
    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[MODEL_IDS[model]],
            marker=marker_by_model[model],
            linestyle=linestyle_by_model[model],
            markersize=6.2,
            label=MODEL_LABELS[model],
        )
        for model in model_order
    ]
    if WIDE:
        fig.legend(
            handles=handles,
            frameon=False,
            ncol=1,
            loc="center right",
            bbox_to_anchor=(1.0, 0.55),
            fontsize=11.5,
            handlelength=1.9,
            handletextpad=0.40,
            labelspacing=0.45,
        )
        fig.subplots_adjust(left=0.055, right=0.855, top=0.87, bottom=0.27, wspace=0.20)
    else:
        fig.legend(
            handles=handles,
            frameon=False,
            ncol=5,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            fontsize=11.5,
            handlelength=1.25,
            handletextpad=0.30,
            columnspacing=0.60,
        )
        fig.subplots_adjust(left=0.07, right=0.995, top=0.88, bottom=0.40, wspace=0.26)
    finish_figure(fig, "fig_phase38_split_progression")


def _factorial_matrices(rows: Sequence[Mapping[str, Any]], model_id: str) -> np.ndarray:
    values = np.full((len(TEMPLATE_ORDER), len(READOUT_RUNS)), np.nan)
    lookup = {
        (row["run_id"], row["eval_template"]): row for row in rows if row["model_id"] == model_id
    }
    for j, run_id in enumerate(READOUT_RUNS.values()):
        for i, template in enumerate(TEMPLATE_ORDER):
            row = lookup[(run_id, template)]
            values[i, j] = 100.0 * float(row["mixed_minus_id"])
    return values


def plot_factorial_heatmap() -> None:
    data = read_json(RESULTS / "phase38_fever_factorial_audit.json")
    rows = data["readout_paired_comparisons"]
    cmap = LinearSegmentedColormap.from_list(
        "probe_shift", ["#005A8D", "#F7F7F5", "#9C3B00"], N=256
    )
    norm = TwoSlopeNorm(vmin=-20.0, vcenter=0.0, vmax=20.0)
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.85), sharey=True)

    image = None
    for panel, (ax, model_id, title) in enumerate(
        zip(axes, ["qwen25_7b", "llama31_8b"], ["Qwen2.5-7B", "Llama-3.1-8B"])
    ):
        values = _factorial_matrices(rows, model_id)
        display = values.copy()
        if model_id == "llama31_8b":
            display[:, 0] = np.nan
        image = ax.imshow(display, cmap=cmap, norm=norm, aspect="auto")

        for i in range(display.shape[0]):
            for j in range(display.shape[1]):
                if np.isnan(display[i, j]):
                    continue
                value = display[i, j]
                text_color = "white" if abs(value) >= 12.0 else COLORS["text"]
                ax.text(
                    j,
                    i,
                    f"{value:+.1f}",
                    ha="center",
                    va="center",
                    fontsize=9.0,
                    color=text_color,
                    fontweight="normal",
                )

        if model_id == "llama31_8b":
            rect = Rectangle(
                (-0.5, -0.5),
                1.0,
                len(TEMPLATE_ORDER),
                facecolor="#ECEFF1",
                edgecolor="#9CA3AF",
                hatch="////",
                linewidth=0.5,
                zorder=2,
            )
            ax.add_patch(rect)
            ax.text(
                0,
                (len(TEMPLATE_ORDER) - 1) / 2,
                "excluded:\nsolver-sensitive",
                ha="center",
                va="center",
                rotation=90,
                fontsize=9.0,
                color="#4B5563",
                zorder=3,
            )

        for boundary in (2.5, 6.5, 10.5):
            ax.axhline(boundary, color="white", linewidth=1.35)
        ax.set_xticks(range(len(READOUT_RUNS)))
        ax.set_xticklabels([READOUT_LABELS[key] for key in READOUT_RUNS], rotation=22, ha="right")
        ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False, length=0)
        ax.set_title(title, pad=24, fontweight="bold")
        ax.set_xticks(np.arange(-0.5, len(READOUT_RUNS), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(TEMPLATE_ORDER), 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=0.45)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if panel == 0:
            ax.set_yticks(range(len(TEMPLATE_ORDER)))
            ax.set_yticklabels([TEMPLATE_LABELS[key] for key in TEMPLATE_ORDER])
        else:
            ax.tick_params(labelleft=False)

    assert image is not None
    colorbar = fig.colorbar(
        image,
        ax=axes,
        orientation="horizontal",
        fraction=0.055,
        pad=0.14,
        aspect=40,
    )
    colorbar.set_label("Three-shift minus ID-only accuracy (percentage points)")
    colorbar.outline.set_linewidth(0.5)
    fig.subplots_adjust(left=0.20, right=0.995, top=0.82, bottom=0.19, wspace=0.08)
    finish_figure(fig, "fig_phase38_factorial_heatmap")


def plot_confound_dimensions() -> None:
    sources = [
        (
            "TruthfulQA controlled shortcut",
            RESULTS / "phase2_truthfulness_confound_ranking_qwen15_3_7b.json",
        ),
        (
            "FEVER claim-label prediction",
            RESULTS / "phase3_fever_confound_ranking_qwen15_3_7b_llama31_8b_phi35_mini.json",
        ),
    ]
    label_map = {
        "template_id": "Template ID",
        "length_bucket": "Length bucket",
        "negation_flag": "Negation flag",
        "source_family": "Source family",
        "topic": "Topic",
    }
    dimensions = [
        ("mean_hidden_decodability_score", "Decodability", "#0072B2", "o"),
        ("mean_target_association_score", "Association", "#D55E00", "s"),
        ("mean_split_instability_score", "Instability", "#009E73", "D"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.35), sharex=True, sharey=True)
    for ax, (title, path) in zip(axes, sources):
        row_by_confound = {
            str(row["confound"]): row for row in read_json(path)["aggregate_ranking"]
        }
        rows = [
            row_by_confound[key]
            for key in [
                "length_bucket",
                "negation_flag",
                "topic",
                "source_family",
                "template_id",
            ]
        ]
        y = np.arange(len(rows))
        for offset, (key, _label, color, marker) in zip((-0.20, 0.0, 0.20), dimensions):
            values = np.array([float(row[key]) for row in rows])
            ax.scatter(
                values,
                y + offset,
                s=16,
                color=color,
                marker=marker,
                edgecolor="white",
                linewidth=0.4,
                zorder=3,
            )
        ax.set_yticks(y)
        ax.set_yticklabels([label_map[row["confound"]] for row in rows])
        ax.set_xlim(-0.02, 1.02)
        ax.set_title(title, loc="left", pad=3, fontweight="bold")
        ax.tick_params(axis="y", length=0)
        clean_axis(ax, grid_axis="x")
    fig.supxlabel("Mean normalized audit dimension", y=0.06)
    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker=marker,
                color=color,
                linestyle="",
                markersize=4,
                label=label,
            )
            for _key, label, color, marker in dimensions
        ],
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        handletextpad=0.3,
        columnspacing=0.7,
        borderaxespad=0.0,
    )
    fig.subplots_adjust(left=0.15, right=0.995, top=0.78, bottom=0.24, wspace=0.10)
    finish_figure(fig, "fig_phase38_confound_ranking")


def plot_mechanism_summary() -> None:
    files = {
        "last_prompt_token": RESULTS / "phase38_fever_factorial_last_prompt_token_mechanism.json",
        "claim_final_token": RESULTS / "phase38_fever_factorial_claim_final_token_mechanism.json",
        "mean_claim": RESULTS / "phase38_fever_factorial_mean_claim_mechanism.json",
        "mean_prompt": RESULTS / "phase38_fever_factorial_mean_prompt_mechanism.json",
    }
    points: list[dict[str, Any]] = []
    for readout, path in files.items():
        environments = read_json(path)["environments"]
        for model_id in ("qwen25_7b", "llama31_8b"):
            for protocol in ("id_selected", "mixed_selected"):
                if (
                    readout == "last_prompt_token"
                    and model_id == "llama31_8b"
                    and protocol == "mixed_selected"
                ):
                    continue
                subset = [
                    row
                    for row in environments
                    if row["model_id"] == model_id and row["selection_protocol"] == protocol
                ]
                points.append(
                    {
                        "readout": readout,
                        "model_id": model_id,
                        "protocol": protocol,
                        "translation": float(
                            np.median([abs(row["class_independent_translation"]) for row in subset])
                        ),
                        "flip_rate": float(
                            np.median([row["paired_hard_prediction_flip_rate"] for row in subset])
                        ),
                        "separation_change": float(
                            np.median([row["class_separation_change"] for row in subset])
                        ),
                        "auroc_change": 100.0
                        * float(
                            np.median(
                                [
                                    row["shifted_metrics"]["auroc_foldwise_weighted"]
                                    - row["id_metrics"]["auroc_foldwise_weighted"]
                                    for row in subset
                                ]
                            )
                        ),
                    }
                )

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.20))
    for point in points:
        marker = "o" if point["model_id"] == "qwen25_7b" else "s"
        filled = point["protocol"] == "mixed_selected"
        color = COLORS[point["readout"]]
        face = color if filled else "white"
        axes[0].scatter(
            point["translation"],
            point["flip_rate"],
            s=28,
            marker=marker,
            facecolor=face,
            edgecolor=color,
            linewidth=1.0,
            zorder=3,
        )
        axes[1].scatter(
            point["separation_change"],
            point["auroc_change"],
            s=28,
            marker=marker,
            facecolor=face,
            edgecolor=color,
            linewidth=1.0,
            zorder=3,
        )
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Median |class-independent translation|")
    axes[0].set_ylabel("Median hard-prediction flip rate")
    axes[1].axhline(0.0, color=COLORS["muted"], linewidth=0.7)
    axes[1].axvline(0.0, color=COLORS["muted"], linewidth=0.7)
    axes[1].set_xlabel("Median class-separation change")
    axes[1].set_ylabel("Median AUROC change (pp)")
    for ax in axes:
        clean_axis(ax, grid_axis="both")
    readout_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=COLORS[key],
            linestyle="",
            markersize=4.0,
            label=READOUT_LABELS[key],
        )
        for key in READOUT_RUNS
    ]
    fig.legend(
        handles=readout_handles,
        frameon=False,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.subplots_adjust(left=0.08, right=0.995, top=0.78, bottom=0.24, wspace=0.25)
    finish_figure(fig, "fig_phase38_mechanism_summary")


def main() -> None:
    configure_style()
    with plt.rc_context(MAIN_FIGURE_RC):
        plot_selection_forest()
        plot_split_progression()
    plot_factorial_heatmap()
    plot_confound_dimensions()
    plot_mechanism_summary()


if __name__ == "__main__":
    main()
