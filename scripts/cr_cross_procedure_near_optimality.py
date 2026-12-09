"""Camera-ready cross-procedure near-optimality audit (see AAAI-27 CR task file)."""

import json
from pathlib import Path
P=str(Path(__file__).resolve().parents[1])+'/'

A=json.load(open(P+'artifacts/results/phase38_fever_page_nested_selection_v2.json'))
B=json.load(open(P+'artifacts/results/phase57_fever_page_inner4cv_selection_v1.json'))
def key(c): return (int(c['layer']), json.dumps(c['config'],sort_keys=True))
out={}
for mid in ['llama31_8b','qwen25_7b']:
    ma=[m for m in A['models'] if m['model_id']==mid][0]; mb=[m for m in B['models'] if m['model_id']==mid][0]
    rows=[]
    for fold in range(5):
        ca=[c for c in ma['candidate_summaries'] if c.get('outer_test_fold',None) in (fold,None)]
        # candidate_summaries is list per fold
        ca=ma['candidate_summaries'][fold]; cb=mb['candidate_summaries'][fold]
        assert ca.get('outer_test_fold',fold)==fold and cb.get('outer_test_fold',fold)==fold, (ca.keys())
        S1={key(c):c for c in ca['candidates']}; S4={key(c):c for c in cb['candidates']}
        assert set(S1)==set(S4), (len(S1),len(S4))
        selA={s['selection_protocol']:key(s) for s in ma['selections'] if s['run_id']=='nested' and s['outer_test_fold']==fold}
        selB={s['selection_protocol']:key(s) for s in mb['selections'] if s['run_id']=='nested' and s['outer_test_fold']==fold}
        def score(c,proto):
            return c['id_validation_accuracy'] if proto=='id_selected' else min(c['id_validation_accuracy'],c['cf_validation_accuracy'])
        r={'fold':fold}
        for proto in ['id_selected','mixed_selected']:
            best4=max(score(c,proto) for c in S4.values()); best1=max(score(c,proto) for c in S1.values())
            r[proto]={'single_choice':selA[proto],'inner4_choice':selB[proto],'same':selA[proto]==selB[proto],
              'eps_under_inner4_pp':round(100*(best4-score(S4[selA[proto]],proto)),3),
              'eps_under_single_pp':round(100*(best1-score(S1[selB[proto]],proto)),3),
              'n_within_0.5pp_inner4':sum(best4-score(c,proto)<=0.005 for c in S4.values()),
              'n_candidates':len(S4)}
        rows.append(r)
    out[mid]=rows
out={'protocol':'cr_fever_cross_procedure_near_optimality_v1','score_definition':{'id_selected':'ID validation accuracy','mixed_selected':'min(ID, development-shift) validation accuracy; four-fold score averages each over four inner folds'},'models':out}
json.dump(out,open(P+'artifacts/results/cr_fever_cross_procedure_near_optimality_v1.json','w'),indent=1)
for mid,rows in out['models'].items():
    for r in rows:
        x=r['mixed_selected']
        if not x['same']: print(mid,r['fold'],x['eps_under_inner4_pp'],x['eps_under_single_pp'])
