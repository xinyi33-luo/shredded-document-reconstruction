"""Analyze cumulative best-of-r random starts from local_search_benchmark.csv.
Usage: python analyze_restarts.py --input results/local_search_benchmark.csv --output results/restart_analysis
Requires: numpy, pandas, matplotlib.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=Path('results/local_search_benchmark.csv'))
    parser.add_argument('--output', type=Path, default=Path('results/restart_analysis'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.input, encoding='utf-8-sig')
    records = []
    for row in data.itertuples(index=False):
        costs = np.asarray(json.loads(row.all_costs), dtype=float)
        if len(costs) != row.restarts or len(costs) == 0:
            raise ValueError(f'Invalid restart count: {row.image}, {row.n}, {row.method}')
        if not np.isclose(costs.min(), row.best_cost):
            raise ValueError(f'Best cost mismatch: {row.image}, {row.n}, {row.method}')
        cumulative = np.minimum.accumulate(costs)
        for r, best in enumerate(cumulative, start=1):
            records.append({
                'image': row.image, 'n': row.n, 'method': row.method,
                'restarts_used': r, 'cumulative_best_cost': best,
                'relative_to_first': best / costs[0],
                'improvement_percent': 100 * (1 - best / costs[0]),
                'dp_optimal_cost': row.dp_optimal_cost,
                'gap_percent': 100 * (best / row.dp_optimal_cost - 1) if pd.notna(row.dp_optimal_cost) and row.dp_optimal_cost > 0 else np.nan,
                'reached_dp_optimum': bool(np.isclose(best, row.dp_optimal_cost, rtol=1e-10, atol=1e-6)) if pd.notna(row.dp_optimal_cost) else None,
            })
    detail = pd.DataFrame(records)
    detail.to_csv(args.output / 'restart_detail.csv', index=False, encoding='utf-8-sig')
    summary = detail.groupby(['method','restarts_used'], as_index=False).agg(
        mean_improvement_percent=('improvement_percent','mean'),
        median_improvement_percent=('improvement_percent','median'),
        mean_relative_to_first=('relative_to_first','mean'))
    optimum = detail[detail['dp_optimal_cost'].notna()].groupby(['method','restarts_used'], as_index=False).agg(
        dp_optimum_hits=('reached_dp_optimum','sum'),
        dp_instances=('reached_dp_optimum','count'),
        mean_gap_percent=('gap_percent','mean'))
    summary = summary.merge(optimum, on=['method','restarts_used'], how='left')
    summary['dp_optimum_rate_percent'] = 100 * summary['dp_optimum_hits'] / summary['dp_instances']
    summary.to_csv(args.output / 'restart_summary.csv', index=False, encoding='utf-8-sig')
    plt.rcParams['font.family'] = 'DejaVu Sans'
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, group in summary.groupby('method'):
        ax.plot(group['restarts_used'], group['mean_improvement_percent'], marker='o', label=method.capitalize())
    ax.set(xlabel='Number of starts (r)', ylabel='Mean improvement vs first start (%)', title='Benefit of random restarts (60 instances per method)')
    ax.set_xticks(range(1,11)); ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(args.output / 'restart_improvement.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, group in summary.groupby('method'):
        ax.plot(group['restarts_used'], group['dp_optimum_rate_percent'], marker='o', label=method.capitalize())
    ax.set(xlabel='Number of starts (r)', ylabel='DP optimum reached (%)', title='Global optimum hit rate (40 instances per method)')
    ax.set_xticks(range(1,11)); ax.set_ylim(0,100); ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(args.output / 'restart_dp_success.png', dpi=180)
    plt.close(fig)
    print(summary[summary.restarts_used.isin([1,3,5,10])].round(2).to_string(index=False))
    print('Saved results to', args.output)

if __name__ == '__main__':
    main()
