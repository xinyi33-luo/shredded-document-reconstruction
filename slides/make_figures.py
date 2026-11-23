"""Rebuild slide figures from archived results; never rerun/overwrite benchmarks."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.matching_cost import load_strips, compute_cost_matrix

OUT = ROOT / 'slides' / 'figures'
OUT.mkdir(exist_ok=True)
BASE = ROOT / 'results' / 'final_benchmark'
ALG = ['greedy', 'beam_search', 'local_search', 'held_karp']
LABEL = ['Greedy', 'Beam (100)', 'Local (10)', 'DP']
# Match the archived analysis PNGs, which are also shown in the deck.
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
MARKERS = ['o', 's', '^', 'D']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42})

def rows(name):
    with (BASE / 'analysis' / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

quality = rows('algorithm_summary.csv')
performance = rows('performance_summary.csv')

# Independently compare archived records and check all plotted aggregates.
records = {}
for computer in ['computer_A', 'computer_B']:
    records[computer] = {}
    for alg in ALG:
        for path in sorted((BASE / computer / alg).glob('*.json')):
            record = json.loads(path.read_text(encoding='utf-8'))
            assert record['status'] == 'ok'
            records[computer][(alg, path.stem)] = record
assert len(records['computer_A']) == len(records['computer_B']) == 220
for key, a in records['computer_A'].items():
    b = records['computer_B'][key]
    for field in ['order', 'total_cost', 'adjacency_accuracy', 'exact_reconstruction']:
        assert a[field] == b[field], (key, field)
for row in quality:
    matching = [r for (a, _), r in records['computer_A'].items()
                if a == row['algorithm'] and r['n_strips'] == int(row['n_strips'])]
    assert len(matching) == 10
    for field, source in [('adjacency_mean', 'adjacency_accuracy'),
                          ('exact_rate', 'exact_reconstruction'), ('ssd_mean', 'total_cost')]:
        assert np.isclose(float(row[field]), np.mean([r[source] for r in matching]))
for row in performance:
    matching = [r for (a, _), r in records[row['computer']].items()
                if a == row['algorithm'] and r['n_strips'] == int(row['n_strips'])]
    for field, source in [('time_mean_s', 'solve_time_s'), ('memory_mean_mib', 'peak_rss_mib')]:
        assert np.isclose(float(row[field]), np.mean([r[source] for r in matching]))

fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.25))
for ai, (alg, label, color, marker) in enumerate(zip(ALG, LABEL, COLORS, MARKERS)):
    rr = sorted([r for r in quality if r['algorithm'] == alg], key=lambda r: int(r['n_strips']))
    for ax, metric in zip(axes, ['adjacency_mean', 'exact_rate']):
        ax.plot([int(r['n_strips']) for r in rr], [100*float(r[metric]) for r in rr],
                label=label, color=color, marker=marker, markersize=6+ai,
                markerfacecolor='none' if ai else color, linestyle=['-', '--', '-', ':'][ai],
                linewidth=1.7, zorder=5-ai)
for ax, title in zip(axes, ['Correct adjacent pairs (%)', 'Exact reconstruction (%)']):
    ax.set_title(title, fontsize=13)
    ax.set_xlabel('Number of strips')
    ax.set_xticks([6, 12, 16, 24, 32])
    ax.grid(alpha=.18)
axes[0].set_ylim(78, 101)
axes[1].set_ylim(-1.5, 25)
axes[1].set_yticks([0, 10, 20])
fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=4,
           frameon=False, bbox_to_anchor=(.5, 1.04), fontsize=12)
fig.tight_layout(rect=(0, 0, 1, .90), w_pad=1.1)
fig.savefig(OUT / 'quality.pdf', bbox_inches='tight')
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.0), sharey=True)
for ax, computer in zip(axes, ['computer_A', 'computer_B']):
    for alg, label, color, marker in zip(ALG, LABEL, COLORS, MARKERS):
        rr = sorted([r for r in performance if r['algorithm'] == alg and r['computer'] == computer],
                    key=lambda r: int(r['n_strips']))
        ax.plot([int(r['n_strips']) for r in rr], [float(r['time_mean_s']) for r in rr],
                label=label, color=color, marker=marker, linewidth=1.8, markersize=5)
    ax.set_yscale('log')
    ax.set_title(computer.replace('_', ' '), fontsize=13)
    ax.set_xlabel('Number of strips')
    ax.set_xticks([6, 12, 16, 24, 32])
    ax.grid(alpha=.18)
axes[0].set_ylabel('Mean solve time (s)')
fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=4,
           frameon=False, bbox_to_anchor=(.5, 1.05), fontsize=12)
fig.tight_layout(rect=(0, 0, 1, .91))
fig.savefig(OUT / 'time.pdf', bbox_inches='tight')
plt.close(fig)

# Exact reconstruction of archived orders, with no retouching or generated imagery.
def save_order(image, n, order, target):
    instance = ROOT / 'data' / 'processed' / image / f'n{n:03d}_seed42'
    strips = load_strips(instance)
    Image.fromarray(np.concatenate([strips[i] for i in order], axis=1).astype(np.uint8)).save(OUT / target)
    return strips

save_order('kodim07', 8, list(range(8)), 'shuffled.png')
meta = json.loads((ROOT / 'data/processed/kodim07/n008_seed42/metadata.json').read_text())
save_order('kodim07', 8, meta['correct_order'], 'ground_truth.png')
example = records['computer_A'][('held_karp', 'kodim01_n8')]
strips = save_order('kodim01', 8, example['order'], 'ssd_optimum.png')
meta = json.loads((ROOT / 'data/processed/kodim01/n008_seed42/metadata.json').read_text())
save_order('kodim01', 8, meta['correct_order'], 'example_truth.png')
C = compute_cost_matrix(strips)
truth_cost = sum(C[i, j] for i, j in zip(meta['correct_order'][:-1], meta['correct_order'][1:]))
dp_cost = sum(C[i, j] for i, j in zip(example['order'][:-1], example['order'][1:]))
assert dp_cost == example['total_cost'] < truth_cost
original_ids = [meta['permutation'][i]+1 for i in example['order']]

macros = [r'\newcommand{\TruthCost}{' + f'{truth_cost:,.0f}' + '}',
          r'\newcommand{\OptCost}{' + f'{dp_cost:,.0f}' + '}',
          r'\newcommand{\ExampleOrder}{' + ','.join(map(str, original_ids)) + '}']
(OUT / 'values.tex').write_text('\n'.join(macros)+'\n', encoding='utf-8')
(OUT.parent / 'data_check.json').write_text(json.dumps({
    'paired_records_checked': 220, 'quality_groups_checked': len(quality),
    'performance_groups_checked': len(performance),
    'example': {'image': 'kodim01', 'n': 8, 'true_ssd': truth_cost,
                'optimal_ssd': dp_cost, 'predicted_original_ids_1based': original_ids},
    'quality_population': 'computer_A only; computer_B is a reproducibility check',
    'timing': 'one solve per instance; means across ten different images; no warmup',
}, ensure_ascii=False, indent=2), encoding='utf-8')
print('Verified 220 paired records, 22 quality groups and 44 performance groups.')
print('Example:', truth_cost, dp_cost, original_ids)
