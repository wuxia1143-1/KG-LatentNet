"""Validate fold results and write patient-free aggregate tables."""
import json

from run_ablation import OUT, VARIANTS, inputs, selections
import numpy as np
import pandas as pd


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")


def main():
    data = inputs()
    from analyse_prediction_statistics import METRICS, bootstrap, contrasts, holm, metric

    ex, ds = data[:2]
    fields, missing, rates_by_fold, chosen = selections(data)
    rows = []
    for j, field in enumerate(fields):
        row = dict(field=field, missing_count=int(missing[:, j].sum()), denominator=len(missing),
                   missing_rate=missing[:, j].mean(), deleted_all_missing=chosen["all_missing"][j],
                   deleted_missing_gt70=chosen["missing_gt70"][j])
        row.update({f"train_fold_{i}_missing_rate": rates_by_fold[i, j] for i in range(5)})
        rows.append(row)
    save("imaging_fields", rows)

    y = ds["endpoint_tbr_y"].reshape(-1).astype(float)
    fold = np.full(len(y), -1)
    pred = {k: np.full((len(y), 1), np.nan) for k in (*VARIANTS, "clinical")}
    choices = []
    for i in range(5):
        _, test = ex.partitions(ds, i)
        assert (fold[test] == -1).all()
        fold[test] = i
        clinical = []
        for variant in VARIANTS:
            with np.load(OUT / f"{variant}_{i}.npz") as z:
                np.testing.assert_array_equal(z["test"], test)
                np.testing.assert_array_equal(z["truth"], y[test])
                pred[variant][test, 0] = z["kg"]
                clinical.append(z["clinical"])
                choices.append(dict(variant=variant, fold=i, n_test=len(test), config=z["config"].item()))
        np.testing.assert_array_equal(*clinical)
        pred["clinical"][test, 0] = clinical[0]
    assert all(np.isfinite(v).all() for v in pred.values())
    np.testing.assert_array_equal(np.bincount(fold), [89, 89, 89, 89, 88])
    save("clinical_selections", choices)

    draws = bootstrap(y, pred, fold, draws=20000, seed=202611031)
    rows = []
    fold_rows = []
    for variant, v in pred.items():
        lo, hi = np.quantile(draws[variant], [.025, .975], axis=0)
        for j, (m, estimate) in enumerate(zip(METRICS, metric(y, v)[0])):
            rows.append(dict(variant=variant, metric=m, n=len(y), estimate=estimate,
                             ci_low=lo[j], ci_high=hi[j]))
        for i in range(5):
            test = fold == i
            fold_rows.append(dict(variant=variant, fold=i, n=int(test.sum()),
                                  **dict(zip(METRICS, metric(y[test], v[test])[0]))))
    save("performance", rows)
    save("fold_performance", fold_rows)
    paired = contrasts(y, pred, draws, [(k, "clinical") for k in VARIANTS], draws=1000000, seed=202611032)
    paired["estimand"] = "KG minus clinical selection, one composite prediction per patient"
    holm(paired, "p_holm_4", paired.metric.isin(["MAE", "RMSE"]))
    # A per-experiment correction makes the effect of the broader family inspectable.
    for variant in VARIANTS:
        holm(paired, "p_holm_2", paired.model_a.eq(variant) & paired.metric.isin(["MAE", "RMSE"]))
    save("paired_vs_clinical", paired)

    # Validate the zero-information control against the original archived KG predictions.
    archive = pd.concat([pd.read_csv(ex.FINAL / f"fold_{i}/private_predictions.csv",
                                    dtype={"patient_id": str}) for i in range(5)])
    original = archive[archive.model.eq("full")].set_index("patient_id").loc[
        np.asarray(ds["patient_id"]).astype(str)]
    np.testing.assert_allclose(original.y_true, y, atol=5e-7, rtol=0)
    np.testing.assert_array_equal(original.fold, fold)
    checks = dict(n=len(y), control_variants_have_identical_predictions=True,
                  max_abs_deviation_from_original_full_when_only_fully_missing_removed=float(
                      np.max(abs(original.y_pred.to_numpy()-pred["all_missing"][:, 0]))),
                  cohort_gt70_matches_train_folds=(np.all((rates_by_fold > .70) == chosen["missing_gt70"],
                                                         axis=1)).tolist())
    (OUT / "verification.json").write_text(json.dumps(checks, indent=2))
    print("VALIDATED", len(y), "patients", len(fold_rows), "model-fold results", flush=True)


if __name__ == "__main__":
    main()
