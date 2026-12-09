"""Leakage test for the fully nested joint stacker (camera-ready Tables 30-31)."""

import json
import random

import numpy as np

from probe_hygiene.fever_joint_output_stacker_nested import build_nested_audit

TEMPLATES = ["claim_plain", "fact_check", "verification_question"]
FACTORIAL = {"original_claim_plain": "claim_plain", "original_fact_check": "fact_check",
             "original_verification_question": "verification_question"}
WORDS = ["alpha", "beta", "gamma", "delta", "omega", "sigma", "kappa", "theta"]


def write_fixture(tmp_path, labels, feature_labels):
    rng = np.random.default_rng(0)
    n = len(labels)
    rows, emb_rows = [], []
    for i in range(n):
        sid = f"c{i}"
        claim = " ".join(random.Random(i).choice(WORDS) for _ in range(5)) + (" yes" if feature_labels[i] else " no")
        emb_rows.append({"semantic_id": sid})
        for t in TEMPLATES:
            rows.append({"semantic_id": sid, "template_id": t, "semantic_fold": i % 5,
                         "target_label": "truthful" if labels[i] else "false", "claim": claim,
                         "page_component": f"p{i // 2}", "negation_flag": "False",
                         "claim_length_words": 6, "prompt_length_words": 9,
                         "source_family": "s", "topic": f"t{i % 3}"})
    signal = np.array([1.0 if feature_labels[int(r["semantic_id"][1:])] else -1.0 for r in rows])
    acts = rng.normal(size=(len(rows), 2, 6)).astype(np.float32)
    acts[:, 1, 0] += signal
    np.savez(tmp_path / "acts.npz", activations=acts, layers=np.array([0, 14]))
    np.save(tmp_path / "e5.npy", rng.normal(size=(n, 4)).astype(np.float32))
    (tmp_path / "e5.jsonl").write_text("".join(json.dumps(r) + "\n" for r in emb_rows))
    (tmp_path / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    logits = []
    for r in rows:
        name = [k for k, v in FACTORIAL.items() if v == r["template_id"]][0]
        logits.append({"selection_protocol": "fixed_zero", "eval_template": name,
                       "semantic_id": r["semantic_id"], "score": float(rng.normal())})
    (tmp_path / "logit.jsonl").write_text("".join(json.dumps(r) + "\n" for r in logits))
    selections = [{"run_id": "nested", "outer_test_fold": k, "selection_protocol": p, "layer": 14,
                   "config": {"classifier": "ridge", "alpha": 1.0}}
                  for k in range(5) for p in ("id_selected", "mixed_selected")]
    (tmp_path / "nested.json").write_text(json.dumps({"models": [{"model_id": "m", "selections": selections}]}))
    config = {"protocol": "test", "nested_result": "nested.json", "metadata": "manifest.jsonl",
              "sentence_embeddings": "e5.npy", "sentence_metadata": "e5.jsonl",
              "models": [{"model_id": "m", "activations": "acts.npz"}],
              "logit_predictions": {"m": "logit.jsonl"}, "template_map": FACTORIAL,
              "templates": TEMPLATES, "train_template": "claim_plain", "bootstrap_samples": 5,
              "tfidf_max_features": 50, "seed": 1}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path


def predictions_for_fold(tmp_path, labels, feature_labels, fold):
    config = write_fixture(tmp_path, labels, feature_labels)
    result, predictions = build_nested_audit(config_path=config, base_dir=tmp_path)
    return result, {(p["base_selection_protocol"], p["method"], p["eval_template"], p["semantic_id"]):
                    (round(p["probability"], 10), p["threshold"])
                    for p in predictions if p["outer_test_fold"] == fold}


def test_outer_fold_predictions_do_not_depend_on_its_own_labels(tmp_path):
    rng = random.Random(3)
    labels = [rng.random() < 0.5 for _ in range(100)]
    flipped = [(not y) if i % 5 == 0 else y for i, y in enumerate(labels)]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    # Features stay fixed; only the target labels of outer fold 0 are flipped.
    result, base = predictions_for_fold(tmp_path / "a", labels, labels, 0)
    _, perturbed = predictions_for_fold(tmp_path / "b", flipped, labels, 0)
    assert base.keys() == perturbed.keys()
    assert base == perturbed
    assert {r["meta_train_template"] for r in result["fold_records"]} == {"claim_plain"}
    # 3 methods x 2 protocols x 3 templates x 20 claims in fold 0
    assert len(base) == 3 * 2 * 3 * 20
