import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "generate_aaai27_canonical_metrics.py"


def load_generator():
    spec = importlib.util.spec_from_file_location("canonical_metrics", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_canonical_headline_uses_page_component_result() -> None:
    module = load_generator()
    manifest = module.build_manifest(ROOT)

    assert manifest["canonical_fold_protocol"] == "all_evidence_page_component_disjoint_v2"
    assert manifest["headline"]["llama_page_test_delta_pp"] == pytest.approx(
        -1.74017401740174
    )
    assert manifest["llama_semantic_group_sensitivity"][
        "mixed_minus_id_pp"
    ] == pytest.approx(-4.350435043504351)
    assert manifest["headline"]["llama_page_inner4_test_delta_pp"] == pytest.approx(
        1.5601560156015602
    )
    assert manifest["sources"]["canonical_page_component"]["path"].endswith(
        "phase38_fever_page_nested_selection_v2.json"
    )
    assert manifest["sources"]["true_inner4_page_component"]["path"].endswith(
        "phase57_fever_page_inner4cv_selection_v1.json"
    )


def test_repeat_sources_and_macros_distinguish_selection_protocols() -> None:
    module = load_generator()
    manifest = module.build_manifest(ROOT)
    historical = manifest["historical_single_inner_phase40_repeats"]
    inner4 = manifest["phase58_inner4_repeats"]
    macros = module.tex_macros(manifest)

    assert historical["audit_phase"] == "phase40"
    assert historical["selection_protocol"] == "single_inner_holdout"
    assert inner4["audit_phase"] == "phase58"
    assert inner4["selection_protocol"] == "true_inner_4fold_cv"
    assert manifest["sources"]["historical_single_inner_phase40_repeats"][
        "path"
    ].endswith("phase40_fever_repeated_nested_selection_v1.json")
    assert manifest["sources"]["phase58_inner4_repeats"]["path"].endswith(
        "phase58_fever_repeated_inner4_selection_v1.json"
    )
    assert historical["models"]["llama31_8b"]["min_pp"] == pytest.approx(
        -1.8901890189018902
    )
    assert inner4["models"]["llama31_8b"]["min_pp"] == pytest.approx(
        -1.4551455145514552
    )
    assert r"\PhaseFortySingleInnerLlamaRepeatMeanPP" in macros
    assert r"\PhaseFiftyEightInnerFourLlamaRepeatMeanPP" in macros
    assert (
        r"\newcommand{\LlamaRepeatMeanPP}{\PhaseFortySingleInnerLlamaRepeatMeanPP}"
        in macros
    )


def test_generated_headline_files_are_current() -> None:
    module = load_generator()
    manifest = module.build_manifest(ROOT)
    generated = ROOT / "paper" / "generated"

    expected_json = module.json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    assert (generated / "canonical_headline_metrics.json").read_text() == expected_json
    assert (generated / "canonical_headline_metrics.tex").read_text() == module.tex_macros(
        manifest
    )


def test_selection_figure_uses_distinct_protocol_sources() -> None:
    source = (ROOT / "scripts" / "make_phase38_paper_figures.py").read_text()

    assert 'semantic_data = read_json(RESULTS / "phase38_fever_nested_selection_v2.json")' in source
    assert (
        'page_data = read_json(RESULTS / "phase38_fever_page_nested_selection_v2.json")'
        in source
    )
    assert "phase57_fever_page_inner4cv_selection_v1.json" in source
    assert "semantic_comparisons," in source
    assert "page_comparisons," in source
    assert "inner4_comparisons," in source


def test_main_text_uses_generated_canonical_headline() -> None:
    source = (ROOT / "paper" / "main.tex").read_text()

    assert r"\input{generated/canonical_headline_metrics.tex}" in source
    assert r"\PageTestDeltaPP" in source
    assert r"\InnerFourTestDeltaPP" in source
    assert "reverses by 4.4 points" not in source
    assert "under page-disjoint evidence-component folds" not in source
