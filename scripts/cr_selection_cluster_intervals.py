"""Page-component clustered intervals for the FEVER selection comparisons (AAAI-27 camera-ready).

Paired one-shift minus ID-only accuracy differences are resampled by evidence-page component
(stratified by outer fold). Exact duplicate claims never cross components, so components also
cover duplicate-claim groups. A cluster sign-flip randomization test is reported alongside.
Intervals remain conditional on realized folds, selected configurations and fitted models.
"""
from __future__ import annotations

import collections
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/phase38_fever_all_evidence_page_component_disjoint_v2.jsonl.gz"
SOURCES = {
    "semantic_v2": ROOT / "artifacts/predictions/phase38_fever_nested_selection_predictions.compact.jsonl.gz",
    "page_single_inner": ROOT / "artifacts/predictions/phase38_fever_page_nested_selection_v2_predictions.compact.jsonl.gz",
    "page_inner4": ROOT / "artifacts/predictions/phase57_fever_page_inner4cv_selection_v1_predictions.compact.jsonl.gz",
}
OUT = ROOT / "artifacts/results/cr_fever_selection_cluster_intervals_v1.json"
B, FLIPS, SEED = 10000, 20000, 2027


def opener(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def main() -> None:
    with opener(MANIFEST) as handle:
        rows = [json.loads(line) for line in handle]
    comp = {r["semantic_id"]: r["page_component"] for r in rows}
    claim = {r["semantic_id"]: r["claim"].strip().lower() for r in rows}
    claim_comps = collections.defaultdict(set)
    for sid, text in claim.items():
        claim_comps[text].add(comp[sid])
    crossing = sum(len(v) > 1 for v in claim_comps.values())
    rng = np.random.default_rng(SEED)
    results = []
    for source, path in SOURCES.items():
        data = collections.defaultdict(dict)
        with opener(path) as handle:
            for line in handle:
                r = json.loads(line)
                key = (r["model_id"], r["run_id"], r["eval_template"], r["selection_protocol"])
                data[key][r["semantic_id"]] = (bool(r["correct"]), int(r["outer_test_fold"]))
        for (model, run, template, proto) in sorted(data):
            if proto != "mixed_selected":
                continue
            mixed = data[(model, run, template, "mixed_selected")]
            ident = data.get((model, run, template, "id_selected"))
            if ident is None:
                continue
            ids = sorted(mixed)
            d = np.array([int(mixed[s][0]) - int(ident[s][0]) for s in ids], float)
            folds = np.array([mixed[s][1] for s in ids])
            clusters = np.array([comp[s] for s in ids])
            per_fold = []
            for fold in np.unique(folds):
                idx = np.where(folds == fold)[0]
                _, inv = np.unique(clusters[idx], return_inverse=True)
                per_fold.append((np.bincount(inv, weights=d[idx]), np.bincount(inv)))
            draws = np.empty(B)
            for b in range(B):
                s = n = 0.0
                for sums, cnt in per_fold:
                    k = rng.integers(0, len(sums), len(sums))
                    s += sums[k].sum()
                    n += cnt[k].sum()
                draws[b] = s / n
            sums_all = np.concatenate([p[0] for p in per_fold])
            obs = abs(sums_all.sum())
            null = np.abs(rng.choice([-1.0, 1.0], size=(FLIPS, len(sums_all))) @ sums_all)
            p_value = (1 + int((null >= obs - 1e-12).sum())) / (1 + FLIPS)
            results.append(
                {
                    "source": source,
                    "model_id": model,
                    "run_id": run,
                    "eval_template": template,
                    "n": len(ids),
                    "clusters": int(len(sums_all)),
                    "mixed_minus_id": float(d.mean()),
                    "component_bootstrap_95": [float(x) for x in np.quantile(draws, [0.025, 0.975])],
                    "component_signflip_p": float(p_value),
                    "discordant_mixed_only_correct": int((d > 0).sum()),
                    "discordant_id_only_correct": int((d < 0).sum()),
                }
            )
    OUT.write_text(
        json.dumps(
            {
                "protocol": "cr_fever_selection_page_component_cluster_intervals_v1",
                "unit": "evidence-page component, stratified by outer fold",
                "duplicate_claim_groups_crossing_components": crossing,
                "bootstrap_samples": B,
                "signflip_draws": FLIPS,
                "seed": SEED,
                "comparisons": results,
            },
            indent=2,
        )
        + "\n"
    )
    for r in results:
        lo, hi = r["component_bootstrap_95"]
        print(r["source"], r["model_id"], r["run_id"], r["eval_template"],
              f"{100*r['mixed_minus_id']:+.2f} [{100*lo:+.2f},{100*hi:+.2f}] p={r['component_signflip_p']:.1e} k={r['clusters']}")
    print("duplicate groups crossing components:", crossing)


if __name__ == "__main__":
    main()
