"""Verify patient pairing and export aggregate performance and comparison tables."""

import json
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "results/tbr_only_fair_comparison_20261125_v1"))
from analyse_original import archived_predictions
from analyse_comparison import ex, bootstrap, contrasts, holm, metric
import numpy as np
import pandas as pd

NEW = ("vimts", "tfmixer", "llapdiff")
METRICS = ("MAE", "RMSE", "R2")
PAPER_ORDER = ("full", "clinical_selected24", "random_forest", "xgboost", "hyperimts",
               "dhgas", "trans", "tgnn4i", "kedgn", "graphcare", "grud", *NEW)


def main():
    ds, _, _, _ = ex.load_shared_data(ROOT)
    y, folds, pred = archived_predictions(ds)
    selection = []
    for name in NEW:
        values = np.full(len(y), np.nan)
        for fold in range(5):
            _, test = ex.partitions(ds, fold)
            with np.load(HERE / f"private_folds/{name}_{fold}.npz", allow_pickle=False) as file:
                np.testing.assert_array_equal(file["test"], test)
                np.testing.assert_array_equal(file["truth"], y[test])
                assert np.isnan(values[test]).all() and (folds[test]==fold).all()
                assert file["seed_predictions"].shape==(3,len(test))
                np.testing.assert_array_equal(file["pred"],file["seed_predictions"].mean(0))
                values[test] = file["pred"]
                for seed, epoch in enumerate(file["epochs"]):
                    selection.append(dict(model=name, fold=fold, seed_index=seed, epochs=int(epoch)))
        assert np.isfinite(values).all()
        pred[name] = values[:, None]
    assert set(pred) == set(PAPER_ORDER)
    draws = bootstrap(y, pred, folds, draws=20000, seed=202611031)
    rows = []
    for name in PAPER_ORDER:
        low, high = np.quantile(draws[name], [.025,.975], axis=0)
        for i, key in enumerate(METRICS):
            rows.append(dict(model=name, metric=key, n=len(y), estimate=metric(y,pred[name])[0][i],
                             ci_low=low[i], ci_high=high[i]))
    paired = contrasts(y,pred,draws,[("full",name) for name in NEW],draws=200000,seed=202611033)
    holm(paired, "p_holm_6_new", paired.metric.isin(METRICS[:2]))
    paired["estimand"] = "KG minus comparator, one three-seed composite prediction per patient"
    pd.DataFrame(rows).to_csv(HERE/"comparison_performance.csv",index=False)
    paired.to_csv(HERE/"paired_new_comparators.csv",index=False)
    pd.DataFrame(selection).to_csv(HERE/"selected_epochs.csv",index=False)
    print("AGGREGATE_COMPLETE",len(y),len(PAPER_ORDER),len(selection),flush=True)


if __name__=="__main__":
    main()
