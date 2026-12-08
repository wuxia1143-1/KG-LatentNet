"""Aggregate patient-paired learning curves and equal-workload CPU benchmarks."""

import argparse
import json
import os
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / 'results/reviewer1_2_delayed_readout_cost_learning_20261109'
MODELS = ('full', 'random_forest', 'xgboost', 'clinical_selected24')
SIZES = (25, 50, 75, 100)
METRICS = ('MAE', 'RMSE', 'R2')


def metrics(y, pred):
    residual = pred-y[..., None, None]
    mae = np.abs(residual).mean(axis=-3)
    mse = np.square(residual).mean(axis=-3)
    r2 = 1.-mse/y.var(axis=-1)[..., None, None]
    return np.stack([mae, np.sqrt(mse), r2], axis=-1)


def bootstrap(y, pred, fold, draws=20000):
    rng = np.random.default_rng(20261109)
    groups = [np.flatnonzero(fold == k) for k in range(5)]
    samples = []
    for start in range(0, draws, 500):
        count = min(500, draws-start)
        idx = np.column_stack([rng.choice(g, size=(count,len(g)), replace=True) for g in groups])
        samples.append(metrics(y[idx], pred[idx]))
    return np.concatenate(samples)


def estimate_row(estimate, draws):
    lo, hi = np.quantile(draws, [.025,.975])
    return dict(estimate=estimate, ci_low=lo, ci_high=hi)


def learning(out):
    pred, counts = [], {}
    reference = None
    for pct in SIZES:
        dirs = [out / f'f{pct}_outer{i}' for i in range(5)]
        frame = pd.concat([pd.read_csv(d / 'private_oof.csv') for d in dirs]).sort_values('patient_index')
        assert frame.patient_index.tolist() == list(range(444))
        check = frame[['patient_index','fold','truth']].to_numpy()
        if reference is None:
            reference = check
        else:
            np.testing.assert_array_equal(check, reference)
        counts[pct] = [json.loads((d / 'complete.json').read_text())['n_train'] for d in dirs]
        pred.append(frame[list(MODELS)].to_numpy())
    y, fold = reference[:,2], reference[:,1].astype(int)
    pred = np.stack(pred, axis=1)
    actual = metrics(y, pred)
    sampled = bootstrap(y, pred, fold)
    # Positive growth means lower error or larger R2, respectively.
    direction = np.array([1.,1.,-1.])
    growth = (actual[0]-actual[-1])*direction
    growth_boot = (sampled[:,0]-sampled[:,-1])*direction
    rows, trends, margins = [], [], []
    for m, model in enumerate(MODELS):
        for j, metric in enumerate(METRICS):
            trends.append(dict(model=model, comparison='improvement_25_to_100', metric=metric,
                               **estimate_row(growth[m,j],growth_boot[:,m,j])))
            if m > 0:
                trends.append(dict(model=model, comparison='KG_improvement_minus_baseline', metric=metric,
                                   **estimate_row(growth[0,j]-growth[m,j],growth_boot[:,0,j]-growth_boot[:,m,j])))
            for s, pct in enumerate(SIZES):
                n = counts[pct]
                rows.append(dict(model=model, percent=pct, train_mean=np.mean(n), train_min=min(n),
                                 train_max=max(n), oof_patients=444, metric=metric,
                                 **estimate_row(actual[s,m,j], sampled[:,s,m,j])))
                if m > 0:
                    margins.append(dict(baseline=model, percent=pct, metric=metric,
                                        **estimate_row((actual[s,m,j]-actual[s,0,j])*direction[j],
                                                       (sampled[:,s,m,j]-sampled[:,s,0,j])*direction[j])))
    tables = {'learning_curve':pd.DataFrame(rows), 'learning_growth':pd.DataFrame(trends),
              'learning_paired_margins':pd.DataFrame(margins)}
    for name, table in tables.items():
        table.to_csv(out / f'{name}.csv', index=False)
    return tables


def cost(out):
    folds = [json.loads((out / f'cpu_fit_fold{i}.json').read_text()) for i in range(5)]
    timer = pd.read_csv(out / 'cpu_inference_repetitions.csv')
    assert len(timer) == 5*4*3*31 and len(folds) == 5
    rows = []
    for name in MODELS:
        seconds = [f['training_s'][name] for f in folds]
        sizes = [f['model_sizes'][name] for f in folds]
        sized = dict(members=sizes[0]['members'], neural_each=sizes[0]['neural_each'],
                     neural_total=sizes[0]['neural_total'], readout_coefficients=sizes[0]['readout_coefficients'],
                     trees_min=min(m['trees'] for m in sizes), trees_max=max(m['trees'] for m in sizes),
                     artifact_mib_median=np.median([m['serialized_bytes'] for m in sizes])/2**20)
        model_times = timer[timer.model == name]
        for label, g in (('1',model_times[model_times.batch==1]), ('8',model_times[model_times.batch==8]),
                         ('whole_fold',model_times[model_times.batch>8])):
            rows.append(dict(model=name, request=label, n_batch_min=g.batch.min(), n_batch_max=g.batch.max(),
                             train_s_median=np.median(seconds), train_s_min=min(seconds), train_s_max=max(seconds),
                             median_ms=g.ms.median(), p95_ms=g.ms.quantile(.95),
                             median_ms_per_patient=(g.ms/g.batch).median(), timing_calls=len(g),
                             replay_max_abs_diff=model_times.max_replay_error.max(), **sized))
    out_table = pd.DataFrame(rows)
    out_table.to_csv(out / 'complexity.csv', index=False)
    return out_table


def figure(table, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none',
                         'axes.spines.top':False,'axes.spines.right':False})
    styles = [('KG-LatentNet', '#096D75', 'o', '-'), ('Random forest', '#A44B2B', 's', '--'),
              ('XGBoost', '#6553A3', 'D', '-.'), ('Clinical baseline', '#526174', '^', ':')]
    fig, axes = plt.subplots(1,2,figsize=(9.4,4.5),sharex=True)
    fig.subplots_adjust(left=.095, right=.977, bottom=.21, top=.72, wspace=.26)
    for ax, metric in zip(axes, ('MAE','RMSE')):
        for model, (name, color, marker, line) in zip(MODELS, styles):
            g = table[(table.model==model)&(table.metric==metric)].sort_values('percent')
            x, y = g.train_mean.to_numpy(), g.estimate.to_numpy()
            ax.fill_between(x, g.ci_low.to_numpy(), g.ci_high.to_numpy(), color=color, alpha=.06, linewidth=0.)
            ax.plot(x,y,label=name,color=color,marker=marker,ls=line,lw=2 if model=='full' else 1.4,ms=5)
        ax.set_title(metric+' ↓', loc='left', fontsize=11, fontweight='semibold', color='#183045')
        ax.set_xticks(x, [str(round(k)) for k in x])
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.tick_params(axis='both',labelsize=9,color='#9AA6B2')
        ax.grid(axis='y',lw=.65,color='#DDE3E8')
        ax.set_axisbelow(True)
        ax.spines[['left','bottom']].set_color('#A9B5BF')
    fig.suptitle('Learning curves on identical held-out patients', x=.095, y=.965, ha='left',
                 fontsize=14, fontweight='bold', color='#183045')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper left',bbox_to_anchor=(.087,.90),ncol=4,frameon=False,fontsize=9)
    fig.text(.54,.125,'Mean training patients per outer fold',ha='center',fontsize=10)
    fig.text(.095,.044,'Nested training subsets. Bands show 95% patient-bootstrap intervals on 444 out-of-fold predictions.',
             ha='left',fontsize=8,color='#51616D')
    fig.savefig(path)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=('learning','cost','plot'))
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.task == 'learning':
        tables = learning(OUT)
        figure(tables['learning_curve'], OUT / 'learning_curve.svg')
        for name, table in tables.items():
            print(name)
            print(table.round(7).to_csv(index=False), end='')
    elif args.task == 'cost':
        print(cost(OUT).round(7).to_csv(index=False), end='')
    else:
        figure(pd.read_csv(args.csv), args.output)
