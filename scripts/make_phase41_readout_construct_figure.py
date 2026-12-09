"""Plot signed readout sensitivity and incremental construct evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "artifacts" / "results"
FACTORIAL = RESULTS / "phase38_fever_factorial_audit.json"
CONVERGENCE = RESULTS / "phase38_fever_factorial_selected_convergence_audit.json"
E5_STACKER = RESULTS / "phase38_fever_stacker_page_component_folds_v2.json"
import os

CAMERA_READY = os.environ.get("PROBE_CAMERA_READY", "1") == "1"
WIDE = os.environ.get("PROBE_WIDE_FIGURES", "1") == "1"
OUTPUT_STACKER = RESULTS / (
    "cr_fever_joint_output_stacker_nested_v2.json"
    if CAMERA_READY
    else "phase39_fever_joint_output_stacker_v2.json"
)
OUTPUT_STACKER_PROTOCOL = (
    "cr_nested_joint_text_metadata_full_output_activation_v2"
    if CAMERA_READY
    else "phase39_oof_joint_text_metadata_full_output_activation_v2"
)
OUTPUT = (
    Path(os.environ.get("PROBE_PAPER_DIR", str(ROOT / "paper")))
    / "figures"
    / "fig_phase41_readout_construct_audit"
)

MODEL_ORDER = ("qwen25_7b", "llama31_8b")
MODEL_LABELS = {
    "qwen25_7b": "Qwen2.5-7B",
    "llama31_8b": "Llama-3.1-8B",
}
MODEL_COLORS = {
    "qwen25_7b": "#0072B2",
    "llama31_8b": "#9C3B00",
}
MODEL_MARKERS = {
    "qwen25_7b": "o",
    "llama31_8b": "s",
}
READOUT_ORDER = (
    "last_prompt_token",
    "claim_final_token",
    "mean_claim",
    "mean_prompt",
)
READOUT_LABELS = {
    "last_prompt_token": "Last prompt",
    "claim_final_token": "Claim final",
    "mean_claim": "Mean claim",
    "mean_prompt": "Mean prompt",
}
RUN_IDS = {readout: f"nested_readout_{readout}" for readout in READOUT_ORDER}

TEXT = "#202124"
MUTED = "#505862"
GRID = "#D8DDE3"
INVALID = "#555D66"
PANEL_BG = "#F5F6F7"
ROW_BG = "#F7F8FA"


def read_json(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIX Two Text", "DejaVu Serif"],
            # Placed at ~0.60\textwidth (about 4.2 in) from a 7.15 in canvas, so
            # fonts are ~1.4x the supplement figures to keep >=7 pt effective size.
            "font.size": 12.6,
            "axes.titlesize": 13.3,
            "axes.labelsize": 12.6,
            "xtick.labelsize": 12.6,
            "ytick.labelsize": 12.6,
            "legend.fontsize": 12.6,
            "axes.linewidth": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def load_factorial_effects() -> Tuple[Dict[Tuple[str, str], Sequence[float]], Sequence[str]]:
    data = read_json(FACTORIAL)
    if data.get("protocol") != "phase38_fever_factorial_nested_v1":
        raise ValueError(f"Unexpected factorial protocol: {data.get('protocol')!r}")
    test_templates = data.get("test_only_templates")
    if not isinstance(test_templates, list) or len(test_templates) != 9:
        raise ValueError("The factorial audit must define exactly nine test-only templates")
    test_set = set(str(value) for value in test_templates)

    lookup: Dict[Tuple[str, str], Dict[str, float]] = {
        (model, readout): {} for model in MODEL_ORDER for readout in READOUT_ORDER
    }
    for row in data.get("readout_paired_comparisons", []):
        model = str(row.get("model_id"))
        run_id = str(row.get("run_id"))
        template = str(row.get("eval_template"))
        if model not in MODEL_ORDER or template not in test_set:
            continue
        readout = next((name for name, expected in RUN_IDS.items() if run_id == expected), None)
        if readout is None:
            continue
        key = (model, readout)
        if template in lookup[key]:
            raise ValueError(f"Duplicate factorial effect for {key} and {template}")
        lookup[key][template] = float(row["mixed_minus_id"])

    effects: Dict[Tuple[str, str], Sequence[float]] = {}
    for key, rows in lookup.items():
        missing = test_set - rows.keys()
        if missing:
            raise ValueError(f"Missing factorial effects for {key}: {sorted(missing)}")
        effects[key] = [rows[str(template)] for template in test_templates]
    return effects, [str(template) for template in test_templates]


def load_incremental_auroc() -> Dict[Tuple[str, str], Tuple[float, float, float]]:
    e5 = read_json(E5_STACKER)
    if e5.get("protocol") != "phase38_nested_validation_score_stacker_v1":
        raise ValueError(f"Unexpected E5 stacker protocol: {e5.get('protocol')!r}")
    if e5.get("split_id") != "page_component_folds_v2":
        raise ValueError(f"Unexpected E5 split: {e5.get('split_id')!r}")

    output = read_json(OUTPUT_STACKER)
    if output.get("protocol") != OUTPUT_STACKER_PROTOCOL:
        raise ValueError(f"Unexpected output stacker protocol: {output.get('protocol')!r}")

    values: Dict[Tuple[str, str], Tuple[float, float, float]] = {}
    for row in e5.get("incremental_comparisons", []):
        if (
            row.get("base_method") == "e5_claim"
            and row.get("base_selection_protocol") == "id_selected"
            and row.get("eval_template") == "verification_question"
            and row.get("model_id") in MODEL_ORDER
        ):
            low, high = row["auroc_delta_outer_fold_bootstrap_95"]
            values[(str(row["model_id"]), "E5 claim")] = (
                float(row["auroc_delta"]),
                float(low),
                float(high),
            )

    for row in output.get("incremental_comparisons", []):
        if (
            row.get("base_selection_protocol") == "id_selected"
            and row.get("eval_template") == "verification_question"
            and row.get("model_id") in MODEL_ORDER
        ):
            low, high = row["cluster_bootstrap_95"]["auroc"]
            values[(str(row["model_id"]), "Text + output")] = (
                float(row["deltas"]["auroc"]),
                float(low),
                float(high),
            )

    expected = {
        (model, baseline) for model in MODEL_ORDER for baseline in ("E5 claim", "Text + output")
    }
    if values.keys() != expected:
        raise ValueError(f"Missing incremental comparisons: {sorted(expected - values.keys())}")
    return values


def load_solver_audit(
    effects: Mapping[Tuple[str, str], Sequence[float]],
    templates: Sequence[str],
) -> set[Tuple[str, str, str]]:
    data = read_json(CONVERGENCE)
    if data.get("protocol") != "phase38_factorial_selected_configuration_convergence_v2":
        raise ValueError(f"Unexpected convergence protocol: {data.get('protocol')!r}")
    excluded = {
        (
            str(row["model_id"]),
            str(row["run_id"]),
            str(row["selection_protocol"]),
        )
        for row in data.get("audits", [])
        if row.get("robust_sensitivity_stable") is False
    }
    expected = {
        ("llama31_8b", "nested_readout_last_prompt_token", "mixed_selected")
    }
    if excluded != expected:
        raise ValueError(f"Unexpected solver-gated run set: {sorted(excluded)}")

    reproduction = data.get("canonical_reproduction", {})
    if (
        int(reproduction.get("evaluation_count", -1)) != 2_079_792
        or int(reproduction.get("mismatch_count", -1)) != 12
        or float(reproduction.get("mismatch_rate", 1.0)) >= 1e-5
    ):
        raise ValueError(f"Unexpected canonical-replay summary: {reproduction}")

    weighted_changes: Dict[Tuple[str, str, str, str], Tuple[int, float]] = {}
    for row in data.get("audits", []):
        for template in row.get("templates", []):
            key = (
                str(row["model_id"]),
                str(row["run_id"]),
                str(row["selection_protocol"]),
                str(template["eval_template"]),
            )
            n = int(template["n"])
            prior_n, prior_sum = weighted_changes.get(key, (0, 0.0))
            weighted_changes[key] = (
                prior_n + n,
                prior_sum + n * float(template["robust_minus_original_accuracy"]),
            )

    for model in MODEL_ORDER:
        for readout in READOUT_ORDER:
            run_id = RUN_IDS[readout]
            if (model, run_id, "mixed_selected") in excluded:
                continue
            for index, template in enumerate(templates):
                changes = []
                for protocol in ("id_selected", "mixed_selected"):
                    n, total = weighted_changes[(model, run_id, protocol, template)]
                    changes.append(total / n)
                effect_drift_pp = 100.0 * (changes[1] - changes[0])
                original_pp = 100.0 * float(effects[(model, readout)][index])
                if abs(effect_drift_pp) > 0.05:
                    raise ValueError(
                        f"Replay changes a displayed effect by {effect_drift_pp:.4f} pp: "
                        f"{model}, {readout}, {template}"
                    )
                if round(original_pp, 1) != round(original_pp + effect_drift_pp, 1):
                    raise ValueError(
                        f"Replay changes one-decimal display: {model}, {readout}, {template}"
                    )
    return excluded


def clean_axis(ax: plt.Axes, *, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.45)
    ax.set_axisbelow(True)
    ax.tick_params(direction="out", length=4.0, width=0.9)


def plot_signed_readouts(
    ax: plt.Axes,
    model: str,
    effects: Mapping[Tuple[str, str], Sequence[float]],
    excluded_runs: set[Tuple[str, str, str]],
    panel: str,
) -> None:
    color = MODEL_COLORS[model]
    rng = np.random.default_rng(4101 if model == "qwen25_7b" else 4102)
    y = np.arange(len(READOUT_ORDER))[::-1]
    for row_y, readout in zip(y, READOUT_ORDER):
        values = 100.0 * np.asarray(effects[(model, readout)], dtype=float)
        invalid = (model, RUN_IDS[readout], "mixed_selected") in excluded_runs
        point_color = INVALID if invalid else color
        if row_y % 2 == 1:
            ax.axhspan(row_y - 0.37, row_y + 0.37, color=ROW_BG, zorder=0)
        if invalid:
            ax.axhspan(row_y - 0.36, row_y + 0.36, color=PANEL_BG, zorder=0)
        jitter = rng.uniform(-0.11, 0.11, size=len(values))
        if invalid:
            ax.scatter(
                values,
                row_y + jitter,
                s=30,
                marker="x",
                color=point_color,
                linewidth=1.2,
                alpha=0.8,
                zorder=2,
            )
        else:
            ax.scatter(
                values,
                row_y + jitter,
                s=26,
                marker="o",
                facecolor=point_color,
                edgecolor=point_color,
                linewidth=0.8,
                alpha=0.78,
                zorder=2,
            )
        if not invalid:
            median = float(np.median(values))
            ax.plot(
                [float(values.min()), float(values.max())],
                [row_y, row_y],
                color=color,
                lw=2.4,
                alpha=0.58,
                solid_capstyle="round",
                zorder=1,
            )
            ax.scatter(
                median,
                row_y,
                marker="D",
                s=52,
                facecolor="white",
                edgecolor=color,
                linewidth=1.55,
                zorder=3,
            )
        else:
            ax.text(
                17.6,
                row_y,
                "excluded by\nsolver gate",
                ha="right",
                va="center",
                fontsize=10.0,
                linespacing=1.1,
                color=INVALID,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.88},
            )

    ax.axvline(0.0, color="#4E5965", lw=1.1, zorder=1)
    ax.set_yticks(y)
    if panel == "A":
        ax.set_yticklabels([READOUT_LABELS[name] for name in READOUT_ORDER])
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
    ax.set_xlim(-16.0, 20.0)
    ax.set_xticks((-15, -5, 0, 10, 20))
    ax.set_ylim(-0.55, 3.55)
    ax.set_title(f"{panel}  {MODEL_LABELS[model]}", loc="left", pad=6, fontweight="bold", color=color)
    clean_axis(ax)


def plot_incremental_auroc(
    ax: plt.Axes,
    values: Mapping[Tuple[str, str], Tuple[float, float, float]],
) -> None:
    baselines = ("E5 claim", "Text + output")
    base_y = np.array([1.0, 0.0])
    offsets = {"qwen25_7b": 0.12, "llama31_8b": -0.12}
    for model in MODEL_ORDER:
        for y, baseline in zip(base_y, baselines):
            value, low, high = values[(model, baseline)]
            value, low, high = 100.0 * value, 100.0 * low, 100.0 * high
            ax.errorbar(
                value,
                y + offsets[model],
                xerr=[[value - low], [high - value]],
                fmt=MODEL_MARKERS[model],
                markersize=6.2,
                color=MODEL_COLORS[model],
                markeredgecolor="white",
                markeredgewidth=0.6,
                elinewidth=1.7,
                capsize=2.8,
                capthick=1.1,
                zorder=3,
            )
            ax.text(
                high + 0.20,
                y + offsets[model],
                f"{value:.1f}",
                ha="left",
                va="center",
                fontsize=12.6,
                color=MODEL_COLORS[model],
            )

    model_handles = [
        Line2D(
            [0],
            [0],
            marker=MODEL_MARKERS[model],
            color="none",
            markerfacecolor=MODEL_COLORS[model],
            markersize=6.0,
            label=MODEL_LABELS[model].split("-")[0].split("2.5")[0],
        )
        for model in MODEL_ORDER
    ]
    ax.legend(
        handles=model_handles,
        loc="lower right",
        frameon=False,
        fontsize=11.0,
        handletextpad=0.15,
        borderaxespad=0.05,
        labelspacing=0.12,
        handlelength=1.0,
    )
    ax.axvline(0.0, color="#4E5965", lw=1.1, zorder=1)
    ax.set_yticks(base_y)
    ax.set_yticklabels(["E5 claim", "Text +\noutput"])
    ax.set_ylim(-0.48, 1.48)
    ax.set_xlim(-2.4 if CAMERA_READY else -0.5, 12.4)
    ax.set_xticks((0, 2, 4, 6, 8, 10))
    ax.set_xlabel(r"vs. baseline (pp)")
    ax.set_title("C  AUROC gain", loc="left", pad=6, fontweight="bold")
    clean_axis(ax)


def make_figure() -> None:
    configure_style()
    effects, templates = load_factorial_effects()
    incremental = load_incremental_auroc()
    excluded_runs = load_solver_audit(effects, templates)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(10.6, 2.0) if WIDE else (7.15, 2.30),
        gridspec_kw={"width_ratios": (1.05, 1.05, 0.98), "wspace": 0.45},
    )
    plot_signed_readouts(axes[0], "qwen25_7b", effects, excluded_runs, "A")
    plot_signed_readouts(axes[1], "llama31_8b", effects, excluded_runs, "B")
    plot_incremental_auroc(axes[2], incremental)
    fig.text(
        0.37 if WIDE else 0.40,
        0.075 if WIDE else 0.185,
        r"Accuracy: three-shift $-$ ID-only (pp)",
        ha="center",
        va="center",
        fontsize=12.6,
    )

    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEXT, markersize=5.4, label="Environment"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=TEXT, markersize=5.6, label="Median"),
        Line2D([0], [0], marker="x", color=INVALID, linestyle="none", markersize=6.0, label="Solver-gated"),
    ]
    if not WIDE:
        fig.legend(
            handles=legend,
            ncol=3,
            frameon=False,
            loc="lower left",
            bbox_to_anchor=(0.47, -0.015) if WIDE else (0.075, 0.0),
            columnspacing=0.95,
            handletextpad=0.35,
        )
    if WIDE:
        fig.subplots_adjust(left=0.105, right=0.99, top=0.85, bottom=0.30)
    else:
        fig.subplots_adjust(left=0.155, right=0.99, top=0.82, bottom=0.38)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(OUTPUT.with_suffix(suffix))
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
