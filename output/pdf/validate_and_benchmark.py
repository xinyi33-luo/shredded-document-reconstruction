"""Supplement archived results with repeated timing and independent solver seeds.

Run from the repository root: python output/pdf/validate_and_benchmark.py
Outputs are confined to output/pdf/validation; core algorithms are unchanged.
"""
from pathlib import Path
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import PIL
from src import greedy, beam_search, local_search, held_karp
from src.matching_cost import load_strips, compute_cost_matrix
from src.evaluation import evaluate_order

OUT = Path(__file__).resolve().parent / 'validation'
OUT.mkdir(parents=True, exist_ok=True)


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def write_csv(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def instance(image, n):
    directory = ROOT / 'data/processed' / image / f'n{n:03d}_seed42'
    strips = load_strips(directory)
    meta = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
    return strips, compute_cost_matrix(strips), meta['correct_order']


def main():
    start = time.perf_counter()
    tests = [
        ['-m', 'unittest', 'tests.test_greedy', 'tests.test_beam_search',
         'tests.test_evaluation', 'supplementary_experiment.test_seam_loss',
         'irregular_reconstruction.test_pipeline', '-v'],
        ['-m', 'tests.test_held_karp'], ['-m', 'tests.test_local_search'],
    ]
    checks = []
    for i, args in enumerate(tests):
        result = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True)
        (OUT / f'test_{i+1}.txt').write_bytes(result.stdout + result.stderr)
        checks.append({'command': [sys.executable, *args], 'returncode': result.returncode})
        print('Test group', i+1, result.returncode, flush=True)
    dump('tests.json', checks)
    if any(x['returncode'] for x in checks):
        raise RuntimeError('Correctness tests failed; inspect test logs.')

    # Independently verify archived paired runs, not just aggregate summaries.
    archive = ROOT / 'results/final_benchmark'
    count = 0
    for a in (archive / 'computer_A').glob('*/*.json'):
        b = archive / 'computer_B' / a.relative_to(archive / 'computer_A')
        x, y = [json.loads(p.read_text(encoding='utf-8')) for p in (a, b)]
        for key in ('order', 'adjacency_accuracy', 'exact_reconstruction', 'total_cost'):
            assert x[key] == y[key], (a, key)
        count += 1
    assert count == 220

    # Keep this timing sample deliberately separate from the 60-input archive.
    timing = []
    for n in (8, 16, 32):
        strips, matrix, truth = instance('kodim07', n)
        solvers = [('greedy', greedy.solve), ('beam_search', beam_search.solve),
                   ('local_search', local_search.solve)]
        if n <= 16:
            solvers.append(('held_karp', held_karp.solve))
        for label, solver in [('cost_matrix', None), *solvers]:
            fn = (lambda: compute_cost_matrix(strips)) if solver is None else (lambda: solver(matrix, seed=42))
            warm = fn()
            for repeat in range(1, 6):
                t0 = time.perf_counter()
                result = fn()
                seconds = time.perf_counter() - t0
                if solver is None:
                    np.testing.assert_array_equal(result, warm)
                else:
                    assert result == warm
                    assert evaluate_order(matrix, result, truth)['status'] == 'ok'
                timing.append(dict(image='kodim07', n=n, algorithm=label, repeat=repeat, seconds=seconds))
            print('Timed', n, label, flush=True)
    write_csv('timing_raw.csv', timing)
    summary = []
    for n, label in dict.fromkeys((r['n'], r['algorithm']) for r in timing):
        values = np.array([r['seconds'] * 1000 for r in timing if r['n'] == n and r['algorithm'] == label])
        summary.append(dict(n=n, algorithm=label, repeats=len(values), median_ms=np.median(values),
                            mean_ms=np.mean(values), sample_sd_ms=np.std(values, ddof=1),
                            min_ms=np.min(values), max_ms=np.max(values)))
    write_csv('timing_summary.csv', summary)

    # Five separate RNG streams; each solve still uses ten insertion starts.
    quality = []
    for image in ('kodim01', 'kodim02', 'kodim05', 'kodim07', 'kodim08',
                  'kodim13', 'kodim14', 'kodim16', 'kodim20', 'kodim21'):
        for n in (8, 16):
            _, matrix, truth = instance(image, n)
            optimum = json.loads((archive / 'computer_B/held_karp' / f'{image}_n{n}.json').read_text())['total_cost']
            for seed in (0, 1, 2, 3, 4):
                order = local_search.solve(matrix, seed=seed)
                result = evaluate_order(matrix, order, truth)
                gap = (result['total_cost'] / optimum - 1) * 100
                assert gap >= -1e-9
                quality.append(dict(image=image, n=n, seed=seed, adjacency=result['adjacency_accuracy'],
                    exact=int(result['exact_reconstruction']), gap_percent=gap,
                    dp_hit=int(abs(result['total_cost'] - optimum) <= 1e-8), order=json.dumps(order)))
        print('Seeds checked', image, flush=True)
    write_csv('seed_raw.csv', quality)
    per_seed = []
    for n in (8, 16):
        for seed in range(5):
            rows = [r for r in quality if r['n'] == n and r['seed'] == seed]
            per_seed.append(dict(n=n, seed=seed, adjacency_percent=np.mean([r['adjacency'] for r in rows])*100,
                exact_percent=np.mean([r['exact'] for r in rows])*100,
                gap_percent=np.mean([r['gap_percent'] for r in rows]),
                dp_hit_percent=np.mean([r['dp_hit'] for r in rows])*100))
    write_csv('seed_summary.csv', per_seed)
    tracked = ['src/matching_cost.py', 'src/greedy.py', 'src/beam_search.py',
               'src/local_search.py', 'src/held_karp.py', 'src/evaluation.py']
    dump('run.json', dict(date_local='2026-12-13', python=sys.version, numpy=np.__version__,
        pillow=PIL.__version__, platform=platform.platform(), cpu='Intel Core i5-1035G1',
        physical_cores=4, logical_processors=8, application_workers=1, numeric_threads=1,
        warmups=1, timing_repeats=5, timing_scope='function call only; no I/O, scoring or rendering',
        seed_scope='10 images x n in [8,16] x seeds [0,1,2,3,4]; ten insertion starts per solve',
        archived_equal_records=count, elapsed_s=time.perf_counter()-start,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in tracked}))
    print('Completed', flush=True)


if __name__ == '__main__':
    main()
