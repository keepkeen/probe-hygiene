"""Generate the canonical AAAI-27 headline metrics from frozen result JSON files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "artifacts" / "results"
GENERATED = ROOT / "paper" / "generated"

SEMANTIC_RESULT = RESULTS / "phase38_fever_nested_selection_v2.json"
PAGE_RESULT = RESULTS / "phase38_fever_page_nested_selection_v2.json"
PHASE40_REPEATED_RESULT = RESULTS / "phase40_fever_repeated_nested_selection_v1.json"
INNER4_RESULT = RESULTS / "phase57_fever_page_inner4cv_selection_v1.json"
PHASE58_REPEATED_RESULT = RESULTS / "phase58_fever_repeated_inner4_selection_v1.json"


def read_json(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def comparison(
    result: Mapping[str, Any],
    *,
    model_id: str,
    run_id: str,
    eval_template: str,
) -> Mapping[str, Any]:
    matches = [
        row
        for row in result["paired_comparisons"]
        if row["model_id"] == model_id
        and row["run_id"] == run_id
        and row["eval_template"] == eval_template
    ]
    if len(matches) != 1:
        raise ValueError(
            "Expected one paired comparison for "
            f"{model_id}/{run_id}/{eval_template}; found {len(matches)}"
        )
    return matches[0]


def repeated_summary(
    result: Mapping[str, Any], *, model_id: str, eval_template: str
) -> Mapping[str, Any]:
    matches = [
        row
        for row in result["mixed_minus_id_summaries"]
        if row["model_id"] == model_id and row["eval_template"] == eval_template
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one repeated summary for {model_id}/{eval_template}; "
            f"found {len(matches)}"
        )
    return matches[0]


def percent(value: float) -> float:
    return 100.0 * float(value)


def latex_p(value: float) -> str:
    """Format a p-value as one-significant-digit LaTeX scientific notation."""
    mantissa, exponent = f"{float(value):.0e}".split("e")
    return rf"{int(mantissa)}\times10^{{{int(exponent)}}}"


def build_manifest(root: Path = ROOT) -> dict[str, Any]:
    results = root / "artifacts" / "results"
    semantic_path = results / SEMANTIC_RESULT.name
    page_path = results / PAGE_RESULT.name
    phase40_repeated_path = results / PHASE40_REPEATED_RESULT.name
    inner4_path = results / INNER4_RESULT.name
    phase58_repeated_path = results / PHASE58_REPEATED_RESULT.name
    semantic = read_json(semantic_path)
    page = read_json(page_path)
    phase40_repeated = read_json(phase40_repeated_path)
    inner4 = read_json(inner4_path)
    phase58_repeated = read_json(phase58_repeated_path)

    semantic_test = comparison(
        semantic,
        model_id="llama31_8b",
        run_id="nested",
        eval_template="verification_question",
    )
    page_rows = {
        template: comparison(
            page,
            model_id="llama31_8b",
            run_id="nested",
            eval_template=template,
        )
        for template in ("claim_plain", "fact_check", "verification_question")
    }
    original_rows = {
        template: comparison(
            semantic,
            model_id="llama31_8b",
            run_id="current_split",
            eval_template=template,
        )
        for template in ("fact_check", "verification_question")
    }
    phase40_repeated_rows = {
        model_id: repeated_summary(
            phase40_repeated,
            model_id=model_id,
            eval_template="verification_question",
        )
        for model_id in ("qwen25_7b", "llama31_8b")
    }
    phase58_repeated_rows = {
        model_id: repeated_summary(
            phase58_repeated,
            model_id=model_id,
            eval_template="verification_question",
        )
        for model_id in ("qwen25_7b", "llama31_8b")
    }
    inner4_rows = {
        model_id: {
            template: comparison(
                inner4,
                model_id=model_id,
                run_id="nested",
                eval_template=template,
            )
            for template in ("claim_plain", "fact_check", "verification_question")
        }
        for model_id in ("qwen25_7b", "llama31_8b")
    }

    page_test = page_rows["verification_question"]
    return {
        "protocol": "aaai27_canonical_headline_metrics_v2",
        "canonical_fold_protocol": "all_evidence_page_component_disjoint_v2",
        "sensitivity_fold_protocol": "semantic_group_v2",
        "sources": {
            "canonical_page_component": {
                "path": str(page_path.relative_to(root)),
                "sha256": sha256(page_path),
            },
            "semantic_sensitivity": {
                "path": str(semantic_path.relative_to(root)),
                "sha256": sha256(semantic_path),
            },
            "historical_single_inner_phase40_repeats": {
                "path": str(phase40_repeated_path.relative_to(root)),
                "sha256": sha256(phase40_repeated_path),
            },
            "true_inner4_page_component": {
                "path": str(inner4_path.relative_to(root)),
                "sha256": sha256(inner4_path),
            },
            "phase58_inner4_repeats": {
                "path": str(phase58_repeated_path.relative_to(root)),
                "sha256": sha256(phase58_repeated_path),
            },
        },
        "llama_original_semantic_split": {
            template: {
                "mixed_minus_id_pp": percent(row["mixed_minus_id"]),
                "conditional_paired_bootstrap_95_pp": [
                    percent(value)
                    for value in row["mixed_minus_id_paired_bootstrap_95"]
                ],
            }
            for template, row in original_rows.items()
        },
        "llama_semantic_group_sensitivity": {
            "mixed_minus_id_pp": percent(semantic_test["mixed_minus_id"]),
            "conditional_paired_bootstrap_95_pp": [
                percent(value)
                for value in semantic_test["mixed_minus_id_paired_bootstrap_95"]
            ],
        },
        "llama_canonical_page_component": {
            template: {
                "id_accuracy": float(row["id_accuracy"]),
                "mixed_accuracy": float(row["mixed_accuracy"]),
                "mixed_minus_id_pp": percent(row["mixed_minus_id"]),
                "conditional_paired_bootstrap_95_pp": [
                    percent(value)
                    for value in row["mixed_minus_id_paired_bootstrap_95"]
                ],
                "paired_exact_sign_p_holm": float(row["paired_exact_sign_p_holm"]),
            }
            for template, row in page_rows.items()
        },
        "historical_single_inner_phase40_repeats": {
            "audit_phase": "phase40",
            "selection_protocol": "single_inner_holdout",
            "eval_template": "verification_question",
            "models": {
                model_id: {
                    "mean_pp": percent(row["mean"]),
                    "min_pp": percent(row["min"]),
                    "max_pp": percent(row["max"]),
                }
                for model_id, row in phase40_repeated_rows.items()
            },
        },
        "phase58_inner4_repeats": {
            "audit_phase": "phase58",
            "selection_protocol": "true_inner_4fold_cv",
            "eval_template": "verification_question",
            "models": {
                model_id: {
                    "mean_pp": percent(row["mean"]),
                    "min_pp": percent(row["min"]),
                    "max_pp": percent(row["max"]),
                }
                for model_id, row in phase58_repeated_rows.items()
            },
        },
        "true_inner4_page_component": {
            model_id: {
                template: {
                    "id_accuracy": float(row["id_accuracy"]),
                    "mixed_accuracy": float(row["mixed_accuracy"]),
                    "mixed_minus_id_pp": percent(row["mixed_minus_id"]),
                    "conditional_paired_bootstrap_95_pp": [
                        percent(value)
                        for value in row["mixed_minus_id_paired_bootstrap_95"]
                    ],
                    "paired_exact_sign_p_holm": float(
                        row["paired_exact_sign_p_holm"]
                    ),
                }
                for template, row in template_rows.items()
            }
            for model_id, template_rows in inner4_rows.items()
        },
        "headline": {
            "llama_page_test_id_accuracy": float(page_test["id_accuracy"]),
            "llama_page_test_mixed_accuracy": float(page_test["mixed_accuracy"]),
            "llama_page_test_delta_pp": percent(page_test["mixed_minus_id"]),
            "llama_page_inner4_test_delta_pp": percent(
                inner4_rows["llama31_8b"]["verification_question"]["mixed_minus_id"]
            ),
        },
    }


def tex_macros(manifest: Mapping[str, Any]) -> str:
    original = manifest["llama_original_semantic_split"]
    page = manifest["llama_canonical_page_component"]
    semantic = manifest["llama_semantic_group_sensitivity"]
    phase40_repeated = manifest["historical_single_inner_phase40_repeats"]["models"]
    phase58_repeated = manifest["phase58_inner4_repeats"]["models"]
    inner4 = manifest["true_inner4_page_component"]
    page_test = page["verification_question"]
    llama_inner4 = inner4["llama31_8b"]
    lines = [
        "% Generated by scripts/generate_aaai27_canonical_metrics.py; do not edit.",
        rf"\newcommand{{\OriginalDevGainPP}}{{{original['fact_check']['mixed_minus_id_pp']:.1f}}}",
        rf"\newcommand{{\OriginalTestGainPP}}{{{original['verification_question']['mixed_minus_id_pp']:.1f}}}",
        rf"\newcommand{{\PageIDDeltaPP}}{{{page['claim_plain']['mixed_minus_id_pp']:.1f}}}",
        rf"\newcommand{{\PageDevDeltaPP}}{{{page['fact_check']['mixed_minus_id_pp']:.1f}}}",
        rf"\newcommand{{\PageTestDeltaPP}}{{{page_test['mixed_minus_id_pp']:.1f}}}",
        rf"\newcommand{{\PageTestCILowPP}}{{{page_test['conditional_paired_bootstrap_95_pp'][0]:.1f}}}",
        rf"\newcommand{{\PageTestCIHighPP}}{{{page_test['conditional_paired_bootstrap_95_pp'][1]:.1f}}}",
        rf"\newcommand{{\SemanticSensitivityDeltaPP}}{{{semantic['mixed_minus_id_pp']:.1f}}}",
        rf"\newcommand{{\InnerFourIDDeltaPP}}{{{llama_inner4['claim_plain']['mixed_minus_id_pp']:.1f}}}",
        rf"\newcommand{{\InnerFourDevDeltaPP}}{{{llama_inner4['fact_check']['mixed_minus_id_pp']:.1f}}}",
        rf"\newcommand{{\InnerFourTestDeltaPP}}{{{llama_inner4['verification_question']['mixed_minus_id_pp']:.1f}}}",
        rf"\newcommand{{\InnerFourTestCILowPP}}{{{llama_inner4['verification_question']['conditional_paired_bootstrap_95_pp'][0]:.1f}}}",
        rf"\newcommand{{\InnerFourTestCIHighPP}}{{{llama_inner4['verification_question']['conditional_paired_bootstrap_95_pp'][1]:.1f}}}",
        rf"\newcommand{{\PageTestSignP}}{{{latex_p(page_test['paired_exact_sign_p_holm'])}}}",
        rf"\newcommand{{\InnerFourTestSignP}}{{{latex_p(llama_inner4['verification_question']['paired_exact_sign_p_holm'])}}}",
        "% Two-decimal variants used by the Figure 1 TikZ teaser.",
        rf"\newcommand{{\PageTestDeltaPPTwo}}{{{page_test['mixed_minus_id_pp']:.2f}}}",
        rf"\newcommand{{\InnerFourTestDeltaPPTwo}}{{{llama_inner4['verification_question']['mixed_minus_id_pp']:.2f}}}",
        rf"\newcommand{{\PhaseFortySingleInnerLlamaRepeatMeanPP}}{{{phase40_repeated['llama31_8b']['mean_pp']:.2f}}}",
        rf"\newcommand{{\PhaseFortySingleInnerLlamaRepeatMinPP}}{{{phase40_repeated['llama31_8b']['min_pp']:.2f}}}",
        rf"\newcommand{{\PhaseFortySingleInnerLlamaRepeatMaxPP}}{{{phase40_repeated['llama31_8b']['max_pp']:.2f}}}",
        rf"\newcommand{{\PhaseFortySingleInnerQwenRepeatMeanPP}}{{{phase40_repeated['qwen25_7b']['mean_pp']:.2f}}}",
        rf"\newcommand{{\PhaseFortySingleInnerQwenRepeatMinPP}}{{{phase40_repeated['qwen25_7b']['min_pp']:.2f}}}",
        rf"\newcommand{{\PhaseFortySingleInnerQwenRepeatMaxPP}}{{{phase40_repeated['qwen25_7b']['max_pp']:.2f}}}",
        rf"\newcommand{{\PhaseFiftyEightInnerFourLlamaRepeatMeanPP}}{{{phase58_repeated['llama31_8b']['mean_pp']:.2f}}}",
        rf"\newcommand{{\PhaseFiftyEightInnerFourLlamaRepeatMinPP}}{{{phase58_repeated['llama31_8b']['min_pp']:.2f}}}",
        rf"\newcommand{{\PhaseFiftyEightInnerFourLlamaRepeatMaxPP}}{{{phase58_repeated['llama31_8b']['max_pp']:.2f}}}",
        rf"\newcommand{{\PhaseFiftyEightInnerFourQwenRepeatMeanPP}}{{{phase58_repeated['qwen25_7b']['mean_pp']:.2f}}}",
        rf"\newcommand{{\PhaseFiftyEightInnerFourQwenRepeatMinPP}}{{{phase58_repeated['qwen25_7b']['min_pp']:.2f}}}",
        rf"\newcommand{{\PhaseFiftyEightInnerFourQwenRepeatMaxPP}}{{{phase58_repeated['qwen25_7b']['max_pp']:.2f}}}",
        "% Backward-compatible aliases: historical Phase 40 single-inner repeats.",
        r"\newcommand{\LlamaRepeatMeanPP}{\PhaseFortySingleInnerLlamaRepeatMeanPP}",
        r"\newcommand{\LlamaRepeatMinPP}{\PhaseFortySingleInnerLlamaRepeatMinPP}",
        r"\newcommand{\LlamaRepeatMaxPP}{\PhaseFortySingleInnerLlamaRepeatMaxPP}",
        r"\newcommand{\QwenRepeatMeanPP}{\PhaseFortySingleInnerQwenRepeatMeanPP}",
        r"\newcommand{\QwenRepeatMinPP}{\PhaseFortySingleInnerQwenRepeatMinPP}",
        r"\newcommand{\QwenRepeatMaxPP}{\PhaseFortySingleInnerQwenRepeatMaxPP}",
    ]
    return "\n".join(lines) + "\n"


def write_outputs(root: Path = ROOT) -> tuple[Path, Path]:
    generated = root / "paper" / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(root)
    json_path = generated / "canonical_headline_metrics.json"
    tex_path = generated / "canonical_headline_metrics.tex"
    json_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tex_path.write_text(tex_macros(manifest), encoding="utf-8")
    return json_path, tex_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--check", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    root = args.root.resolve()
    manifest = build_manifest(root)
    expected_json = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    expected_tex = tex_macros(manifest)
    generated = root / "paper" / "generated"
    json_path = generated / "canonical_headline_metrics.json"
    tex_path = generated / "canonical_headline_metrics.tex"
    if args.check:
        if not json_path.exists() or json_path.read_text(encoding="utf-8") != expected_json:
            raise SystemExit(f"Stale canonical metrics: {json_path}")
        if not tex_path.exists() or tex_path.read_text(encoding="utf-8") != expected_tex:
            raise SystemExit(f"Stale canonical metrics: {tex_path}")
        print("canonical headline metrics are current")
        return
    generated.mkdir(parents=True, exist_ok=True)
    json_path.write_text(expected_json, encoding="utf-8")
    tex_path.write_text(expected_tex, encoding="utf-8")
    print(json_path)
    print(tex_path)


if __name__ == "__main__":
    main()
