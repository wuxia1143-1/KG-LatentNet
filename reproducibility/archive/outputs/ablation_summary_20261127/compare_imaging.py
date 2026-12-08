"""Summarize all imaging ablations against the archived complete-input fit."""
from pathlib import Path
import sys

PREVIOUS = Path("/root/KG_LatentNet_Project_444/results/tbr_only_fair_comparison_20261125_v1")
sys.path.insert(0, str(PREVIOUS))
from analyse_comparison import ROOT, bootstrap, contrasts, ex, holm
from analyse_original import archived_predictions
import numpy as np

VARIANTS = ("all_missing", "missing_gt70", "baseline_tbr_only")


def main():
    ds, _, _, _ = ex.load_shared_data(ROOT)
    y, folds, archived = archived_predictions(ds)
    pred = {"full": archived["full"]}
    for kind in VARIANTS:
        output = np.full((len(y), 1), np.nan)
        for fold in range(5):
            _, test = ex.partitions(ds, fold)
            if kind == "baseline_tbr_only":
                file, key = PREVIOUS / f"pred_full_{fold}.npz", "full"
            else:
                file = ROOT / "results/imaging_missingness_ablation_20261126" / f"{kind}_{fold}.npz"
                key = "kg"
            with np.load(file) as data:
                np.testing.assert_array_equal(data["test"], test)
                np.testing.assert_array_equal(data["truth"], y[test])
                output[test, 0] = data[key].ravel()
        assert np.isfinite(output).all()
        pred[kind] = output
    # The original missing-field check found only floating-point roundoff.
    np.testing.assert_allclose(pred["all_missing"], pred["full"], atol=5e-15, rtol=0)
    draws = bootstrap(y, pred, folds, draws=20000, seed=202611031)
    paired = contrasts(y, pred, draws, [(k, "full") for k in VARIANTS],
                       draws=1000000, seed=202611032)
    paired["estimand"] = "Imaging ablation minus full, one composite prediction per patient"
    holm(paired, "p_holm_6", paired.metric.isin(["MAE", "RMSE"]))
    paired.to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
