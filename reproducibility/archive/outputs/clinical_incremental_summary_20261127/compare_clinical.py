"""Recompute paired contrasts from the controlled Table VII OOF predictions."""
from pathlib import Path
import sys

RESOURCES = Path("/root/KG_LatentNet_Project_444/results/tbr_only_fair_comparison_20261125_v1")
sys.path.insert(0, str(RESOURCES))
from analyse_comparison import ROOT, ex, bootstrap, contrasts, holm
from analyse_original import archived_predictions
import numpy as np
import pandas as pd

CLINICAL_RF = ("RF_TBR", "RF_Clinical", "RF_Clinical_Treatment",
               "RF_TBR_Clinical_Treatment", "RF_All_Clinical")


def main():
    ds, _, _, _ = ex.load_shared_data(ROOT)
    y, fold, archive = archived_predictions(ds)
    ids = np.asarray(ds["patient_id"]).astype(str)
    predictions = {"full": archive["full"]}

    directories = ROOT / "final_jbhi_robust_readout/jobs"
    frame = pd.concat([pd.read_csv(directories / f"classical_outer{j}/patient_oof_predictions.csv",
                                  dtype={"patient_id": str}) for j in range(5)])
    for name in CLINICAL_RF:
        group = frame[frame.model.eq(name)]
        assert len(group) == len(y) * 3
        assert set(group["repeat"].unique()) == {0, 1, 2}
        for _, repeat in group.groupby("repeat"):
            aligned = repeat.set_index("patient_id").loc[ids]
            np.testing.assert_allclose(aligned.y_true, y, rtol=0., atol=5e-7)
            np.testing.assert_array_equal(aligned.fold, fold)
        values = group.pivot(index="patient_id", columns="repeat", values="y_pred").loc[ids].to_numpy()
        assert np.isfinite(values).all()
        predictions[name] = values.mean(axis=1, keepdims=True)

    draws = bootstrap(y, predictions, fold, draws=20000, seed=202611031)
    result = contrasts(y, predictions, draws, [("full", peer) for peer in CLINICAL_RF],
                       draws=1_000_000, seed=202611032)
    result["estimand"] = "KG minus RF, one composite prediction per patient"
    holm(result, "p_holm_10", result.metric.isin(["MAE", "RMSE"]))
    result.to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
