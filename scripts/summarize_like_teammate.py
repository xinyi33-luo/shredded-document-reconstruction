"""将统一评价的逐实例 CSV 汇总为与 greedy_summary CSV 相同的 23 列格式。
运行: python scripts/summarize_like_teammate.py
"""
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / 'results/unified_benchmark/unified_benchmark.csv'
OUTPUT = ROOT / 'results/unified_benchmark/unified_summary.csv'
COLUMNS = [
    'algorithm', 'algorithm_variant', 'data_seed', 'solver_seed', 'beam_width',
    'n_strips', 'n_runs', 'n_valid', 'n_failed', 'exact_reconstruction_rate',
    *[f'{metric}_{stat}' for metric in
      ('adjacency_accuracy', 'total_cost', 'solve_time_s', 'peak_rss_mib')
      for stat in ('count', 'mean', 'std')], 'source_json'
]
VARIANTS = {
    'src.held_karp:solve': 'held_karp_exact',
    'src.local_search:solve': 'multi_start_insertion_restarts10',
}

def parse_float(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None

def is_true(value):
    return str(value).strip().lower() in ('true', '1')

def main():
    with INPUT.open(encoding='utf-8-sig', newline='') as f:
        data = list(csv.DictReader(f))
    groups = defaultdict(list)
    for record in data:
        key = (record['algorithm'], record['data_seed'], record['solver_seed'], int(record['n_strips']))
        groups[key].append(record)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for (algorithm, data_seed, solver_seed, n), records in sorted(groups.items()):
            valid = [r for r in records if r['status'] == 'ok']
            out = dict(algorithm=algorithm, algorithm_variant=VARIANTS.get(algorithm, ''),
                       data_seed=data_seed, solver_seed=solver_seed, beam_width='',
                       n_strips=n, n_runs=len(records), n_valid=len(valid),
                       n_failed=len(records)-len(valid),
                       exact_reconstruction_rate=sum(is_true(r['exact_reconstruction']) for r in valid)/len(records),
                       source_json='')
            for metric in ('adjacency_accuracy', 'total_cost', 'solve_time_s', 'peak_rss_mib'):
                values = [v for r in valid if (v := parse_float(r[metric])) is not None]
                out[f'{metric}_count'] = len(values)
                out[f'{metric}_mean'] = statistics.fmean(values) if values else ''
                out[f'{metric}_std'] = statistics.pstdev(values) if values else ''
            writer.writerow(out)
    print(f'Saved: {OUTPUT}')
    print(f'Rows: {len(groups)}, individual runs: {len(data)}')
    print('Failures:', sum(r['status'] != 'ok' for r in data))

if __name__ == '__main__':
    main()
