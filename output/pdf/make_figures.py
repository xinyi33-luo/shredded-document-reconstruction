"""Rebuild report figures and numerical tables from archived raw records."""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG = HERE / 'figures'
FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42})


def rows(path):
    with (ROOT / path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def main():
    names = ['greedy', 'beam_search', 'local_search', 'held_karp']
    labels = ['Greedy', 'Beam (B=100)', 'Local (Insertion)', 'Held-Karp DP']
    colors = ['#007c91', '#d07822', '#8b58a3', '#333333']
    sizes = [6, 8, 12, 16, 24, 32]
    raw = []
    hashes = {}
    for alg in names:
        for p in sorted((ROOT / 'results/final_benchmark/computer_A' / alg).glob('*.json')):
            d = json.loads(p.read_text(encoding='utf-8'))
            d['name'] = alg
            d['image'] = p.stem.split('_n')[0]
            raw.append(d)
            hashes[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    assert len(raw) == 220
    summary = {}
    for alg in names:
        for n in sizes:
            rr = [r for r in raw if r['name'] == alg and r['n_strips'] == n]
            if not rr:
                continue
            assert len(rr) == 10
            summary[alg, n] = dict(adj=np.mean([r['adjacency_accuracy'] for r in rr])*100,
                exact=sum(r['exact_reconstruction'] for r in rr),
                time=np.mean([r['solve_time_s'] for r in rr])*1000,
                memory=np.mean([r['peak_rss_mib'] for r in rr]))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.8), layout='constrained')
    for alg, label, color in zip(names, labels, colors):
        ns = [n for n in sizes if (alg, n) in summary]
        for ax, key in zip(axes, ('adj', 'exact')):
            y = [summary[alg, n][key] * (10 if key == 'exact' else 1) for n in ns]
            ax.plot(ns, y, marker='o' if alg != 'held_karp' else 'x', color=color,
                    linestyle='-' if alg != 'held_karp' else ':', label=label, linewidth=1.6)
            ax.set_xticks(sizes)
            ax.set_xlabel('Number of strips n')
            ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Directed adjacency accuracy (%)')
    axes[0].set_ylim(75, 101)
    axes[1].set_ylabel('Exact reconstruction (%)')
    axes[1].set_ylim(-1, 25)
    axes[1].legend(fontsize=8, loc='upper right')
    fig.savefig(FIG / 'quality.pdf')
    plt.close(fig)

    lines = []
    for n in sizes:
        values = []
        for alg in names:
            d = summary.get((alg, n))
            values.append(f"{d['adj']:.2f} / {d['exact']}" if d else '--')
        lines.append(str(n)+' & '+' & '.join(values)+r' \\')
    (FIG / 'quality_rows.tex').write_text('\n'.join(lines)+'\n\\bottomrule\n', encoding='utf-8')

    # A causal counterexample to equating objective optimum with correct recovery.
    instance = ROOT / 'data/processed/kodim01/n008_seed42'
    meta = json.loads((instance / 'metadata.json').read_text(encoding='utf-8'))
    strips = [np.array(Image.open(p).convert('RGB')) for p in sorted((instance / 'strips').glob('*.png'))]
    record = next(r for r in raw if r['name']=='held_karp' and r['image']=='kodim01' and r['n_strips']==8)
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.35), layout='constrained')
    orders = [list(range(8)), meta['correct_order'], record['order']]
    titles = ['Shuffled input', 'True order: SSD = 2,760,003', 'DP optimum: SSD = 2,134,953']
    for ax, order, title in zip(axes, orders, titles):
        ax.imshow(np.concatenate([strips[i] for i in order], axis=1))
        ax.set_title(title, fontsize=9)
        ax.axis('off')
    axes[2].axvline(95.5, color='#e33030', linewidth=2)
    fig.savefig(FIG / 'counterexample.png', dpi=200)
    plt.close(fig)

    # Regenerate the timing and independent-seed tables from new raw measurements.
    timing = rows('output/pdf/validation/timing_summary.csv')
    table = []
    for alg, label in [('cost_matrix','SSD 构矩阵'), *zip(names, ['Greedy','Beam','Local','DP'])]:
        cells = []
        for n in (8,16,32):
            match = [r for r in timing if r['algorithm']==alg and int(r['n'])==n]
            if match:
                d = match[0]
                cells.append(f"{float(d['median_ms']):.2f} [{float(d['min_ms']):.2f}, {float(d['max_ms']):.2f}]")
            else:
                cells.append('--')
        table.append(label+' & '+' & '.join(cells)+r' \\')
    (FIG / 'timing_rows.tex').write_text('\n'.join(table)+'\n\\bottomrule\n', encoding='utf-8')
    seed = rows('output/pdf/validation/seed_summary.csv')
    table = []
    for n in (8,16):
        rr = [r for r in seed if int(r['n'])==n]
        cells = []
        for key in ('adjacency_percent','exact_percent','gap_percent','dp_hit_percent'):
            vv = [float(r[key]) for r in rr]
            cells.append(f'{np.mean(vv):.2f} $\\pm$ {np.std(vv,ddof=1):.2f}')
        table.append(str(n)+' & '+' & '.join(cells)+r' \\')
    (FIG / 'seed_rows.tex').write_text('\n'.join(table)+'\n\\bottomrule\n', encoding='utf-8')

    # Real predicted layout, globally aligned only; no per-fragment use of truth.
    base = ROOT / 'irregular_reconstruction'
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.45), layout='constrained')
    imgs = [base/'data/ancient_v1/chengjia_n008_seed42/evaluation/original.png',
            base/'results/ancient_v1/chengjia_n008_seed42/input_fragments.png',
            base/'results/ancient_v1/chengjia_n008_seed42/aligned_reconstruction.png']
    for ax, p, title in zip(axes, imgs, ['Original scan','Rotated irregular pieces','Prediction (globally aligned)']):
        ax.imshow(Image.open(p))
        ax.set_title(title, fontsize=9)
        ax.axis('off')
    fig.savefig(FIG / 'irregular.png', dpi=190)
    plt.close(fig)
    (HERE/'validation'/'figure_sources.json').write_text(json.dumps(hashes,indent=2), encoding='utf-8')
    print('Figures and tables rebuilt from 220 archive records and supplemental measurements.')


if __name__=='__main__':
    main()
