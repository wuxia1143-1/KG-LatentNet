"""Render the numbered manuscript tables from audited aggregate CSVs."""

from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent.parent
T=ROOT/'tables'
NAMES={'full':'KG-LatentNet','random_forest':'Random Forest','xgboost':'XGBoost',
       'clinical_selected24':'Strongest clinical baseline','hyperimts':'HyperIMTS','dhgas':'DHGAS',
       'trans':'TRANS','tgnn4i':'TGNN4I','kedgn':'KEDGN','graphcare':'GraphCare','grud':'GRU-D',
       'no_short':'Without short branch','no_delayed':'Without delayed branch','no_knowledge':'Without knowledge prior',
       'no_gate':'Without adaptive gate','shared_response':'Shared time response','matched_no_kg':'Matched no-KG anchor',
       'original_interval_readout':'Original interval readout (whole robust correction removed)',
       'RF_TBR':'RF-TBR','RF_Clinical':'RF-Clinical','RF_Clinical_Treatment':'RF-Clinical+Treat',
       'RF_TBR_Clinical_Treatment':'RF-TBR+Clinical+Treat','RF_All_Clinical':'RF-All Clinical'}
METRICS=('MAE','RMSE','R2')


def read(name):
    return pd.read_csv(T/f'{name}.csv')


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|',
                     *['| '+' | '.join(map(str,r))+' |' for r in rows]])


def interval(r,digits=4):
    return f'{r.estimate:.{digits}f} [{r.ci_low:.{digits}f}, {r.ci_high:.{digits}f}]' if pd.notna(r.estimate) else '—'


def performance(csv,order):
    f=read(csv).set_index(['model','metric'])
    best={};baseline={}
    for m in METRICS:
        key=lambda name:f.loc[(name,m),'estimate']*(1 if m!='R2' else -1)
        best[m]=min(order,key=key)
        baseline[m]=min((n for n in order if n!='full'),key=key)
    rows=[]
    for n in order:
        cells=[]
        for m in METRICS:
            s=interval(f.loc[(n,m)])
            if n==best[m]:s=f'**{s}**'
            if n==baseline[m] and csv!='expanded_ablation_performance':s+=' †'
            cells.append(s)
        rows.append([NAMES[n],*cells])
    return table(['Method or variant','MAE ↓ [95% CI]','RMSE ↓ [95% CI]','R² ↑ [95% CI]'],rows)


def main():
    out=['# Updated manuscript tables',
         'All model-dependent estimates use the final delayed-readout KG-LatentNet or its corresponding controls. Bold indicates best overall. † identifies the best comparator for that metric. The CIs are unadjusted patient-level intervals.',
         '## Table V. Follow-up TBR prediction',
         performance('TableV_main',('full','random_forest','xgboost','clinical_selected24','hyperimts','dhgas','trans','tgnn4i','kedgn','graphcare','grud')),
         '## Primary paired comparisons',
         table(['Comparator','Metric','KG minus comparator [95% CI]','Raw P','Holm P (6 tests)'],[
             [NAMES[r.model_b],r.metric,f'{r.delta:+.5f} [{r.ci_low:+.5f}, {r.ci_high:+.5f}]',f'{r.p_raw:.6f}',f'{r.p_holm_6:.6f}']
             for r in read('primary_paired').itertuples() if r.metric!='R2']),
         '## Table VI. Components and readout ablation',
         performance('expanded_ablation_performance',('full','no_short','no_delayed','no_knowledge','no_gate','shared_response','original_interval_readout','matched_no_kg'))]
    a=read('expanded_ablation_statistics')
    out += [table(['Variant','Metric','Variant minus KG [95% CI]','Raw P','Holm P (five components)','Holm P (six variants)'],[
        [NAMES[r.model_a],r.metric,f'{r.delta:+.5f} [{r.ci_low:+.5f}, {r.ci_high:+.5f}]',f'{r.p_raw:.6f}',
         f'{r.p_holm_ablation5:.6f}' if pd.notna(r.p_holm_ablation5) else '—',
         f'{r.p_holm_ablation6:.6f}' if pd.notna(r.p_holm_ablation6) else '—']
        for r in a.itertuples() if r.metric in ('MAE','RMSE')]),
        'The five-component family includes the two single-branch removals, removal of prior knowledge, removal of the gate and the shared-response control. The six-variant family adds the whole robust-correction removal. The matched no-KG anchor is reported separately.',
        '## Table VII. Clinical incremental prediction',
        performance('TableVII_clinical',('full','RF_TBR','RF_Clinical','RF_Clinical_Treatment','RF_TBR_Clinical_Treatment','RF_All_Clinical','clinical_selected24')),
        '## Table VIII. Follow-up window and clinical subgroups']
    sub=read('TableVIII_subgroups').loc[lambda f:f.metric.eq('MAE')].set_index(['group','model'])
    groups=sub.index.get_level_values(0).unique()
    out+=[table(['Subgroup','N','KG MAE','RF MAE','KG minus RF [95% CI]'],[
        [g,int(sub.loc[(g,'full'),'n']),
         f'{sub.loc[(g,"full"),"estimate"]:.4f}' if pd.notna(sub.loc[(g,'full'),'estimate']) else '—',
         f'{sub.loc[(g,"random_forest"),"estimate"]:.4f}' if pd.notna(sub.loc[(g,'random_forest'),'estimate']) else '—',
         interval(sub.loc[(g,'KG minus random_forest')])] for g in groups]),
        'Combined therapy denotes at least two of chemotherapy, radiotherapy, immunotherapy and targeted therapy. The chart-recorded cardiovascular flag is not verified baseline cardiovascular history. Counts for unrecorded flags are shown separately. Groups with fewer than 10 patients have counts only. All subgroup contrasts are exploratory.',
        '## Table IX. Exploratory latent-score associations',
        table(['Score','Indicator','N','Spearman ρ [95% CI]','Raw P','Holm P (15 tests)'],[
          [r.score.capitalize(),r.indicator,r.n,interval(r),f'{r.p_raw:.5f}',f'{r.p_holm_15:.5f}'] for r in read('TableIX_exploratory').itertuples()]),
        'The full model can receive CRP, NLR or IL-6 as inputs. The outcome TBR is also the supervision target. These associations do not constitute independent biological validation.',
        '## Supplement. Held-out representation stability',
        table(['Source of variation','Scalar','Measure','N','Median across folds [95% CI]'],[
          [r.design.replace('_',' '),r.score,r.measure.replace('_',' '),r.n,interval(r,3)]
          for r in read('representation_stability').itertuples() if r.fold=='median']),
        '## Supplement. Chronological validation',
        performance('temporal_holdout',('full','random_forest','xgboost','clinical_selected24')),
        'Temporal cutoff 2023-07-11. Development N=280 and test N=89. The training labels predate the cutoff. The clinical baseline and KG have very similar performance in this test.',
        '## Supplement. Independent later biomarker analysis',
        table(['Marker','Term','Near N','Late N','Effect [95% CI]','Raw P','Holm P (14 tests)'],[
          [r.marker,r.term.replace('_',' '),r.n_near,r.n_late,interval(r),f'{r.p_raw:.4f}',f'{r.p_holm:.4f}']
          for r in read('branch_associations').itertuples()]),
        'The two latest experiments on deployment cost and the learning curves, and the complete secondary analyses, are provided in the CSV tables listed in the package index.']
    (ROOT/'Manuscript_tables_EN.md').write_text('\n\n'.join(out)+'\n',encoding='utf-8')


if __name__=='__main__':main()
