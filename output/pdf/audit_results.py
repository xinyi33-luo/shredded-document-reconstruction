"""Check the report's numerical claims against original inputs and raw records."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src.matching_cost import load_strips, compute_cost_matrix
from src.evaluation import evaluate_order


def read_csv(path):
    with (ROOT/path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def main():
    raw = {}
    pixel_exact = 0
    for directory in sorted((ROOT/'data/processed').glob('kodim*/n*_seed42')):
        meta = json.loads((directory/'metadata.json').read_text(encoding='utf-8'))
        n = meta['n_strips']
        if n not in [6,8,12,16,24,32]:
            continue
        strips = load_strips(directory)
        truth = meta['correct_order']
        original = np.asarray(Image.open(ROOT/'data/raw/kodak'/meta['source_image']).convert('RGB'))
        assert np.array_equal(np.concatenate([strips[i] for i in truth], axis=1), original)
        pixel_exact += 1
        matrix = compute_cost_matrix(strips)
        for alg in ['greedy','beam_search','local_search','held_karp']:
            if alg == 'held_karp' and n>16:
                continue
            p = ROOT/'results/final_benchmark/computer_A'/alg/f'{directory.parent.name}_n{n}.json'
            r = json.loads(p.read_text(encoding='utf-8'))
            check = evaluate_order(matrix,r['order'],truth)
            for key in ['total_cost','adjacency_accuracy','exact_reconstruction']:
                assert r[key] == check[key], (p,key)
            raw[alg,directory.parent.name,n]=r
    assert pixel_exact == 60 and len(raw)==220
    hits = {}
    for alg in ['greedy','beam_search','local_search']:
        gaps = {n:[] for n in [6,8,12,16]}
        hit = 0
        for (a,img,n),r in raw.items():
            if a != alg or n>16:
                continue
            opt = raw['held_karp',img,n]['total_cost']
            assert r['total_cost'] >= opt
            hit += int(r['total_cost']==opt)
            gaps[n].append((r['total_cost']/opt-1)*100)
        hits[alg] = {'hits':hit,'mean_gap_percent':{n:np.mean(g) for n,g in gaps.items()}}
    assert hits['greedy']['hits']==40 and hits['beam_search']['hits']==40
    dp_exact = sum(r['exact_reconstruction'] for (a,_,_),r in raw.items() if a=='held_karp')
    assert dp_exact==8
    supplement = read_csv('supplementary_experiment/formal/instances.csv')
    losses = {}
    for loss in ['ssd','gradient_ssd','gradient_huber']:
        rr = [r for r in supplement if r['loss']==loss]
        assert len(rr)==30
        failed = [r for r in rr if r['exact_reconstruction']=='False']
        for r in failed:
            order,truth = json.loads(r['order']),json.loads(r['correct_order'])
            assert any(order==truth[k:]+truth[:k] for k in range(1,len(truth)))
            assert float(r['total_cost']) < float(r['truth_cost_same_loss'])
        losses[loss]={'instances':len(rr),'failures':len(failed),'all_failures_rotations':True}
    ancient = read_csv('ancient_book_experiment/results/instances.csv')
    assert len(ancient)==72
    irregular = read_csv('irregular_reconstruction/results/ancient_v1/summary.csv')
    report = dict(pixel_exact_inputs=pixel_exact,recomputed_archive_records=len(raw),
        dp_exact=dp_exact,optimization=hits,losses=losses,ancient_records=len(ancient),
        irregular_mean_mask_recall_percent=np.mean([float(r['area_weighted_mask_recall']) for r in irregular])*100)
    (HERE/'validation/claim_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
