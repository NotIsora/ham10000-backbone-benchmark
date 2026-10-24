"""Generate LaTeX tables, number macros and the scaling figure for the paper from one results dir.

Usage:  python make_tables.py [--results results] [--meta splits_seed42.csv]
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

# Mirrors MODEL_SPECS in the notebook (order = table order).
MODELS = {
    'ResNet-50':       ('ImageNet-1k', 'supervised'),
    'DenseNet-121':    ('ImageNet-1k', 'supervised'),
    'EfficientNet-B0': ('ImageNet-1k', 'supervised'),
    'ConvNeXt-Tiny':   ('ImageNet-22k$\\to$1k', 'supervised'),
    'Swin-Tiny':       ('ImageNet-22k$\\to$1k', 'supervised'),
    'ViT-S/16':        ('ImageNet-21k$\\to$1k', 'supervised'),
    'DINOv2-ViT-S/14': ('LVD-142M', 'self-sup.'),
    'BiomedCLIP':      ('PMC-15M', 'image--text'),
    'ViT-B/16':        ('ImageNet-21k$\\to$1k', 'supervised'),
}
FRACS = [10, 25, 50, 100]
SEEDS = 4
CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
N_BOOT = 10_000
ALPHA = 0.05 / (len(MODELS) - 1)  # Bonferroni over the comparisons with the best model


def lr_tex(lr: float) -> str:
    m, e = f'{lr:.0e}'.split('e')
    return f'{m}{{\\times}}10^{{{int(e)}}}' if m != '1' else f'10^{{{int(e)}}}'


def bold_best(cells: dict, means: dict, higher_better: bool = True) -> dict:
    best = (max if higher_better else min)(means, key=means.get)
    return {m: (f'\\textbf{{{c}}}' if m == best else c) for m, c in cells.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=str(HERE / 'results'))
    ap.add_argument('--meta', default=str(HERE / 'splits_seed42.csv'),
                    help='isic_id -> lesion_id for every image, for image/lesion counts and the lesion-level bootstrap')
    args = ap.parse_args()
    res = Path(args.results)
    (HERE / 'tables').mkdir(exist_ok=True)
    (HERE / 'figs').mkdir(exist_ok=True)

    raw = pd.read_csv(res / 'stage2_raw_benchmark_runs.csv')
    raw['pct'] = (raw['label_fraction'] * 100).round().astype(int)
    meta = pd.read_csv(args.meta)
    sm, boot, sm_boot = lesion_bootstrap(res / 'test_predictions', meta.set_index('isic_id')['lesion_id'])
    s1_raw = pd.read_csv(res / 'stage1_lr_tuning_results.csv')
    # v3 tunes each LR over several seeds and selects on the seed mean; v2 has one seed (mean = itself).
    s1 = s1_raw.groupby(['model', 'lr'], as_index=False)['val_macro_f1'].mean()
    sel = dict(pd.read_csv(res / 'stage1_selected_learning_rates.csv').values)

    # Self-check: complete grid, no partial run sneaks into the paper.
    counts = raw.groupby(['pct', 'model']).size()
    for p in FRACS:
        for m in MODELS:
            assert counts.get((p, m), 0) == SEEDS, f'{m} @ {p}%: {counts.get((p, m), 0)}/{SEEDS} seeds'
            assert ((boot['pct'] == p) & (boot['Model'] == m)).sum() == 1, f'bootstrap row missing: {m} @ {p}%'
    assert set(sel) == set(MODELS), f'selected LRs: {sorted(sel)}'

    agg = raw.select_dtypes('number').assign(model=raw['model']).groupby(['pct', 'model']).agg(['mean', 'std'])
    V = {}  # macro name -> value, emitted as \V{name}

    def ms(metric, p, m):
        mu, sd = agg.loc[(p, m), (metric, 'mean')] * 100, agg.loc[(p, m), (metric, 'std')] * 100
        return mu, f'{mu:.2f}$\\pm${sd:.2f}'

    for metric, key in [('test_macro_f1', 'f1'), ('test_balanced_acc', 'bacc'),
                        ('test_auroc', 'auroc'), ('test_ece', 'ece')]:
        for p in FRACS:
            for m in MODELS:
                mu, cell = ms(metric, p, m)
                V[f'{key}:{p}:{m}'] = f'{mu:.2f}'
                V[f'{key}pm:{p}:{m}'] = cell

    # --- Table: main Macro-F1 -------------------------------------------------
    cols = {}
    for p in FRACS:
        means = {m: ms('test_macro_f1', p, m)[0] for m in MODELS}
        cols[p] = bold_best({m: ms('test_macro_f1', p, m)[1] for m in MODELS}, means)
        ranked = sorted(means, key=means.get, reverse=True)
        V[f'best:{p}'] = ranked[0]
        V[f'worst:{p}'] = ranked[-1]
        V[f'spread:{p}'] = f'{means[ranked[0]] - means[ranked[-1]]:.1f}'
        V[f'rank:{p}:BiomedCLIP'] = str(ranked.index('BiomedCLIP') + 1)

    # --- Table: secondary metrics at 10% and 100% ------------------------------
    sec_cols = [(p, metric, hb) for p in (10, 100) for metric, hb in
                [('test_balanced_acc', True), ('test_auroc', True), ('test_ece', False)]]
    sec = {}
    for p, metric, hb in sec_cols:
        sec[(p, metric)] = bold_best({m: ms(metric, p, m)[1] for m in MODELS},
                                     {m: ms(metric, p, m)[0] for m in MODELS}, hb)
    rows = [f'{m} & ' + ' & '.join(sec[(p, mt)][m] for p, mt, _ in sec_cols) + r' \\' for m in MODELS]
    (HERE / 'tables' / 'secondary.tex').write_text('\n'.join([
        r'\begin{tabular}{@{}lcccccc@{}}', r'\toprule',
        r' & \multicolumn{3}{c}{10\% labels} & \multicolumn{3}{c}{100\% labels} \\',
        r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
        r'Model & Bal.\ Acc $\uparrow$ & AUROC $\uparrow$ & ECE $\downarrow$ & Bal.\ Acc $\uparrow$ & AUROC $\uparrow$ & ECE $\downarrow$ \\',
        r'\midrule', *rows, r'\bottomrule', r'\end{tabular}', '']))
    for p in FRACS:
        eces = {m: ms('test_ece', p, m)[0] for m in MODELS}
        V[f'bestece:{p}'] = min(eces, key=eces.get)

    # --- Bootstrap vs best: seed-mean (primary, v3+) and seed-ensemble ---------
    # Macros: <pre>:p:m (F1), <pre>ci:p:m, <pre>best:p, <pre>p:p:m, <pre>nns:p (# not significantly worse).
    def boot_block(df, pre):
        cells = {}
        for p in FRACS:
            sub = df[df['pct'] == p].set_index('Model')
            n_ns = 0
            for m in MODELS:
                r = sub.loc[m]
                f1 = float(r['F1'])
                V[f'{pre}:{p}:{m}'] = f'{f1:.2f}'
                V[f'{pre}ci:{p}:{m}'] = r['95% CI (%)']
                if r['Best?'] == 'BEST':
                    V[f'{pre}best:{p}'] = m
                    cells[(p, m)] = f'\\textbf{{{f1:.2f}}}'
                    continue
                pv = float(r['p (best not better)'])
                sig = bool(r['Significant'])
                V[f'{pre}p:{p}:{m}'] = p_tex(pv)
                V[f'{pre}sig:{p}:{m}'] = 'yes' if sig else 'no'
                n_ns += not sig
                cells[(p, m)] = f'{f1:.2f}' + ('$^{*}$' if sig else '')
            V[f'{pre}nns:{p}'] = str(n_ns)
        return cells

    cells = boot_block(boot, 'ens')
    for p in FRACS:
        for m in MODELS:
            V[f'gain:{p}:{m}'] = f'{float(V[f"ens:{p}:{m}"]) - ms("test_macro_f1", p, m)[0]:.1f}'
    # Main table: mean +- std, starred when the primary (seed-mean) bootstrap finds it significantly worse.
    boot_block(sm, 'sm')
    for p in FRACS:
        for m in MODELS:
            if V.get(f'smsig:{p}:{m}') == 'yes':
                cols[p][m] += '$^{*}$'
    rows = [f'{m} & ' + ' & '.join(cols[p][m] for p in FRACS) + r' \\' for m in MODELS]
    (HERE / 'tables' / 'main_f1.tex').write_text('\n'.join([
        r'\begin{tabular}{@{}lcccc@{}}', r'\toprule',
        r'Model & 10\% & 25\% & 50\% & 100\% \\', r'\midrule', *rows, r'\bottomrule', r'\end{tabular}', '']))
    # Seed-ensemble table (secondary analysis; kept for the supplement)
    rows = [f'{m} & ' + ' & '.join(cells[(p, m)] for p in FRACS) + r' \\' for m in MODELS]
    (HERE / 'tables' / 'bootstrap.tex').write_text('\n'.join([
        r'\begin{tabular}{@{}lcccc@{}}', r'\toprule',
        r'Model & 10\% & 25\% & 50\% & 100\% \\', r'\midrule', *rows, r'\bottomrule', r'\end{tabular}', '']))

    # --- Table: backbones + selected LR ----------------------------------------
    cost_path = res / 'model_cost.csv'  # Step 10 (optional)
    params = dict(pd.read_csv(cost_path)[['Model', 'Params (M)']].values) if cost_path.exists() else {}
    rows = []
    for m, (data, kind) in MODELS.items():
        val = s1[(s1['model'] == m) & np.isclose(s1['lr'], sel[m])]['val_macro_f1'].iloc[0] * 100
        grid = sorted(s1[s1['model'] == m]['lr'])
        edge = r'$^{\dagger}$' if np.isclose(sel[m], grid[0]) or np.isclose(sel[m], grid[-1]) else ''
        size = f' & {params[m]:.1f}' if params else ''
        rows.append(f'{m} & {data} & {kind}{size} & ${lr_tex(sel[m])}${edge} & {val:.1f} \\\\')
        V[f'lr:{m}'] = f'${lr_tex(sel[m])}$'
        if params:
            V[f'params:{m}'] = f'{params[m]:.1f}'
    spread = s1.groupby('model')['val_macro_f1'].agg(lambda x: (x.max() - x.min()) * 100)
    V['lrspread:max'] = f'{spread.max():.1f}'
    V['lrspread:maxmodel'] = spread.idxmax()
    V['lrspread:min'] = f'{spread.min():.1f}'
    V['lrspread:minmodel'] = spread.idxmin()
    # Stage-1 rank under the tuned LR vs under one shared LR (1e-4)
    tuned = {m: s1[(s1['model'] == m) & np.isclose(s1['lr'], sel[m])]['val_macro_f1'].iloc[0] for m in MODELS}
    shared = {m: s1[(s1['model'] == m) & np.isclose(s1['lr'], 1e-4)]['val_macro_f1'].iloc[0] for m in MODELS}
    for name, d in (('tuned', tuned), ('shared', shared)):
        order = sorted(d, key=d.get, reverse=True)
        for m in MODELS:
            V[f's1rank{name}:{m}'] = str(order.index(m) + 1)
    (HERE / 'tables' / 'models.tex').write_text('\n'.join([
        r'\begin{tabular}{@{}lll' + ('r' if params else '') + r'cc@{}}', r'\toprule',
        r'Model & Pretraining data & Type' + (r' & Params (M)' if params else '') + r' & LR & Val F1 \\',
        r'\midrule', *rows, r'\bottomrule', r'\end{tabular}', '']))
    if params:
        cost = pd.read_csv(cost_path).set_index('Model')['Inference img/s (bs256)']
        V['fastest'] = cost.idxmax()
        V['fastest:ips'] = f'{cost.max():,.0f}'

    # --- Linear probe (Step 12, optional): frozen features + logistic regression ---
    probe_path = res / 'linear_probe_split42.csv'
    if probe_path.exists():
        pr = pd.read_csv(probe_path)
        pr['pct'] = (pr['label_fraction'] * 100).round().astype(int)
        pmean = pr.groupby(['pct', 'model'])['test_macro_f1'].mean() * 100
        for p in FRACS:
            gaps = {m: ms('test_macro_f1', p, m)[0] - pmean[(p, m)] for m in MODELS}
            for m in MODELS:
                V[f'probe:{p}:{m}'] = f'{pmean[(p, m)]:.1f}'
            V[f'probebest:{p}'] = max(MODELS, key=lambda m: pmean[(p, m)])
            V[f'probegap:min:{p}'] = f'{min(gaps.values()):.1f}'
            V[f'probegap:max:{p}'] = f'{max(gaps.values()):.1f}'
            if 'ViT-B/16' in MODELS:
                V[f'ctrl:probediff:{p}'] = f'{pmean[(p, "ViT-B/16")] - pmean[(p, "BiomedCLIP")]:.1f}'
        allgaps = [ms('test_macro_f1', p, m)[0] - pmean[(p, m)] for p in FRACS for m in MODELS]
        V['probegap:min'], V['probegap:max'] = f'{min(allgaps):.1f}', f'{max(allgaps):.1f}'

    # --- Temperature scaling (Step 11, optional) ---------------------------------
    cal_path = res / 'calibration_temp_scaling_runs.csv'
    if cal_path.exists():
        cal = pd.read_csv(cal_path).groupby(['fraction', 'Model'])[['ECE', 'ECE (TS)']].mean() * 100
        for p in FRACS:
            for m in MODELS:
                V[f'ecets:{p}:{m}'] = f'{cal.loc[(p, m), "ECE (TS)"]:.1f}'
            ts = cal.loc[p, 'ECE (TS)']
            V[f'ecets:min:{p}'], V[f'ecets:max:{p}'] = f'{ts.min():.1f}', f'{ts.max():.1f}'
            V[f'ecetsbest:{p}'] = ts.idxmin()
        V['ecets:min'], V['ecets:max'] = f'{cal["ECE (TS)"].min():.1f}', f'{cal["ECE (TS)"].max():.1f}'
        V['ece:min'], V['ece:max'] = f'{cal["ECE"].min():.1f}', f'{cal["ECE"].max():.1f}'

    # --- Dataset / protocol numbers ------------------------------------------
    # Test/val labels come from the saved posteriors (identical across runs). Every metadata row
    # maps to a class, so the notebook's split covers all of it and train is the remainder.
    pred = np.load(next((res / 'test_predictions').glob('pred_*_frac100_seed*.npz')))
    y_test, n_val = pred['y_true'], len(pred['val_true'])
    V.update({'nImages': f'{len(meta):,}', 'nLesions': f'{meta["lesion_id"].nunique():,}',
              'nTest': f'{len(y_test):,}', 'nVal': f'{n_val:,}',
              'nTrain': f'{len(meta) - n_val - len(y_test):,}',
              'nRuns': str(len(raw)), 'nStageOne': str(len(s1_raw)),
              'nModels': str(len(MODELS)), 'nBoot': f'{N_BOOT:,}',
              'nTestLesions': f'{meta.set_index("isic_id").loc[pred["isic_ids"].astype(str), "lesion_id"].nunique():,}'})
    for p in FRACS:
        pt = sm[sm['pct'] == p].set_index('Model')['F1']
        b = sm_boot[p]
        V[f'ctrl:diff:{p}'] = f'{pt["ViT-B/16"] - pt["BiomedCLIP"]:.1f}'
        V[f'ctrl:p:{p}'] = p_tex(float(np.mean(b['ViT-B/16'] - b['BiomedCLIP'] <= 0)))
    for c, n in zip(CLASSES, np.bincount(y_test, minlength=len(CLASSES))):
        V[f'testcls:{c}'] = f'{n:,}'
    for p in FRACS:
        eps = raw[raw['pct'] == p]['max_epochs'].unique()
        assert len(eps) == 1, f'mixed epoch budgets at {p}%: {eps}'
        V[f'epochs:{p}'] = str(eps[0])

    lines = ['% Auto-generated by make_tables.py from ' + res.name + ' -- do not edit.']
    lines += [f'\\expandafter\\def\\csname v:{k}\\endcsname{{{v}}}' for k, v in V.items()]
    (HERE / 'numbers.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    plot_scaling(agg, HERE / 'figs' / 'scaling.pdf')
    print(f'OK: {len(V)} macros, 4 tables, 1 figure from {res}')


def p_tex(pv: float) -> str:
    """Relation + value for '$p\\V{...}$', e.g. '{=}0.0123' or '{<}0.0001' (resolution 1/N_BOOT)."""
    return f'{{<}}{1 / N_BOOT:.4f}' if pv == 0 else f'{{=}}{pv:.4f}'


def weighted_macro_f1(w: np.ndarray, y: np.ndarray, pred: np.ndarray, k: int = len(CLASSES)) -> np.ndarray:
    """Macro-F1 for each row of image weights w [B, n] (weight = times the image is drawn); zero_division=0."""
    yt, yp = np.eye(k, dtype=w.dtype)[y], np.eye(k, dtype=w.dtype)[pred]
    tp, denom = 2 * (w @ (yt * yp)), w @ yt + w @ yp
    return np.where(denom > 0, tp / np.maximum(denom, 1), 0.0).mean(1)


def lesion_bootstrap(pred_dir: Path, lesion_of: pd.Series, n_boot: int = N_BOOT):
    """Paired lesion-cluster bootstrap of test Macro-F1 vs the best model, per fraction.

    Images of one lesion are near-duplicates, so lesions (not images) are drawn with replacement: each
    resample is a multinomial count per lesion, applied as a weight to all of its images. Resamples are shared
    by all models (paired). PRIMARY: each seed's predictions scored, then averaged over seeds. SECONDARY: the
    seed ensemble (mean posterior). Returns (seed-mean rows, ensemble rows, {pct: {model: seed-mean boot}})."""
    sm_rows, ens_rows, sm_boot = [], [], {}
    for p in FRACS:
        runs = {}
        for m in MODELS:
            files = sorted(pred_dir.glob(f'pred_{m.replace("/", "-")}_split*_frac{p}_seed*.npz'))
            assert len(files) == SEEDS, f'{m} @ {p}%: {len(files)} prediction files'
            runs[m] = [np.load(f) for f in files]
        ref = runs[next(iter(MODELS))][0]
        y, ids = ref['y_true'], ref['isic_ids'].astype(str)
        assert all((r['isic_ids'].astype(str) == ids).all() and (r['y_true'] == y).all()
                   for rs in runs.values() for r in rs), f'test sets differ at {p}%'
        codes, uniq = pd.factorize(lesion_of.loc[ids])
        draws = np.random.default_rng(0).multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n_boot)
        w = np.vstack([np.ones(len(y)), draws[:, codes]]).astype(np.float32)  # row 0 = original test set
        for rows, pred_sets in ((sm_rows, {m: [r['y_prob'].argmax(1) for r in rs] for m, rs in runs.items()}),
                                (ens_rows, {m: [np.mean([r['y_prob'] for r in rs], 0).argmax(1)] for m, rs in runs.items()})):
            scores = {m: np.mean([weighted_macro_f1(w, y, pr) for pr in ps], 0) for m, ps in pred_sets.items()}
            best = max(MODELS, key=lambda m: scores[m][0])
            for m in MODELS:
                pv = np.nan if m == best else float(np.mean(scores[best][1:] - scores[m][1:] <= 0))
                lo, hi = np.percentile(scores[m][1:], [2.5, 97.5]) * 100
                rows.append({'pct': p, 'Model': m, 'F1': round(scores[m][0] * 100, 2), '95% CI (%)': f'[{lo:.2f}, {hi:.2f}]',
                             'Best?': 'BEST' if m == best else '', 'p (best not better)': pv, 'Significant': pv < ALPHA})
            if rows is sm_rows:
                sm_boot[p] = {m: s[1:] for m, s in scores.items()}
    return pd.DataFrame(sm_rows), pd.DataFrame(ens_rows), sm_boot


def plot_scaling(agg, out: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 7, 'font.family': 'serif'})
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    markers = 'osD^vP*Xh'
    assert len(markers) >= len(MODELS), 'add a marker per model'
    for (m, _), mk in zip(MODELS.items(), markers):
        mu = [agg.loc[(p, m), ('test_macro_f1', 'mean')] * 100 for p in FRACS]
        sd = [agg.loc[(p, m), ('test_macro_f1', 'std')] * 100 for p in FRACS]
        ax.errorbar(FRACS, mu, yerr=sd, marker=mk, ms=3, lw=1, capsize=1.5, label=m)
    ax.set_xscale('log')
    ax.set_xticks(FRACS, [f'{p}%' for p in FRACS])
    ax.minorticks_off()
    ax.set_xlabel('Labelled training fraction')
    ax.set_ylabel('Test Macro-F1 (%)')
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(fontsize=5.5, ncol=2, frameon=False, loc='upper left')
    fig.tight_layout(pad=0.2)
    fig.savefig(out)
    plt.close(fig)


if __name__ == '__main__':
    main()
