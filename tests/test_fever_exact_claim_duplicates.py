import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "audit_fever_exact_claim_duplicates.py"


def load_audit_module():
    spec = importlib.util.spec_from_file_location("duplicate_audit", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_duplicate_audit_and_prediction_sensitivity(tmp_path: Path) -> None:
    module = load_audit_module()
    manifest = tmp_path / "manifest.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    base = [
        ("a", "Same claim.", "truthful", 0),
        ("b", "Same claim.", "false", 0),
        ("c", "Unique claim.", "truthful", 1),
    ]
    manifest_rows = []
    for semantic_id, claim, label, fold in base:
        for template in ("claim_plain", "fact_check", "verification_question"):
            manifest_rows.append(
                    {
                        "semantic_id": semantic_id,
                    "claim": claim,
                    "target_label": label,
                    "semantic_fold": fold,
                    "template_id": template,
                }
            )
    write_jsonl(manifest, manifest_rows)
    prediction_rows = []
    for protocol, predicted in (
        ("id_selected", {"a": "truthful", "b": "truthful", "c": "truthful"}),
        ("mixed_selected", {"a": "false", "b": "false", "c": "truthful"}),
    ):
        for semantic_id, _claim, label, _fold in base:
                prediction_rows.append(
                    {
                        "model_id": "model-a",
                        "semantic_id": semantic_id,
                    "run_id": "nested",
                    "eval_template": "verification_question",
                    "selection_protocol": protocol,
                    "y_true": label,
                    "y_pred": predicted[semantic_id],
                }
            )
    write_jsonl(predictions, prediction_rows)

    result = module.build_audit(manifest, predictions)

    assert result["unique_exact_claim_count"] == 2
    assert result["duplicate_exact_claim_group_count"] == 1
    assert result["contradictory_label_group_count"] == 1
    assert result["contradictory_item_count"] == 2
    assert result["cross_fold_duplicate_group_count"] == 0
    delta = result["test_only_sensitivity"]["model-a"]["mixed_minus_id"]
    assert delta["all"] == 0.0
    assert delta["excluding_contradictions"] == 0.0
