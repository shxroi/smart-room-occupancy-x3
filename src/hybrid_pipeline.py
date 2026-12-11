"""End-to-end hybrid inference helpers and full comparative experiment orchestrator (Models A-E)."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from .config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    DATA_PATH,
    DEFAULT_HP,
    N_CLASSES,
    PROJECT_INFO,
    PSO_BOUNDS,
    PSO_PARAMS,
    PSO_SPACE_SPEC,
    get_experiment_config,
)
from .fuzzy_hvac import evaluate_fuzzy_hvac, fuzzy_decision
from .ga_selector import run_ga_revision
from .preprocessing import load_dataset, make_windows, prepare_data_bundle, valid_window_ends
from .pso_optimizer import run_pso_experiments
from .rnn_model import compute_all_metrics, evaluate_on_test, train_eval_rnn
from .sensor_characteristics import modality_masks


def _to_python(obj):
    if isinstance(obj, dict):
        return {k: _to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_python(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if np.isnan(val) else val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def scale_sensor_frame(
    raw_df: pd.DataFrame,
    features: list[str],
    scaler=None,
    scaler_params: dict | None = None,
) -> np.ndarray:
    """Scale sensor columns using joblib StandardScaler with pure-JSON NumPy fallback."""
    if scaler is not None:
        return scaler.transform(raw_df[features])
    if scaler_params is not None:
        arr = raw_df[features].to_numpy(dtype=float)
        mean = np.asarray(scaler_params["mean"], dtype=float)
        scale = np.asarray(scaler_params["scale"], dtype=float)
        return (arr - mean) / np.where(scale == 0, 1.0, scale)
    raise ValueError("Either scaler or scaler_params must be provided.")


def hybrid_predict_window(
    raw_window: pd.DataFrame,
    model,
    features: list[str],
    selected_features: list[str],
    seq_len: int,
    scaler=None,
    scaler_params: dict | None = None,
) -> dict:
    """Predict occupancy and HVAC decision for a single window (last seq_len rows)."""
    sel_idx = [features.index(f) for f in selected_features]
    Xs = scale_sensor_frame(raw_window.tail(seq_len), features, scaler, scaler_params)[:, sel_idx]
    Xs = Xs.astype("float32")[None, :, :]

    proba = model.predict(Xs, verbose=0)[0]
    pred_class = int(np.argmax(proba))
    exp_occ = float(proba @ np.arange(len(proba), dtype=float))
    co2_val = float(raw_window["S5_CO2"].iloc[-1])
    fz = fuzzy_decision(exp_occ, co2_val)

    return {
        "pred_class": pred_class,
        "expected_occupancy": round(exp_occ, 3),
        "probabilities": [round(float(p), 4) for p in proba],
        "co2_ppm": round(co2_val, 1),
        "hvac": fz,
    }


def hybrid_predict_batch(
    raw_df: pd.DataFrame,
    model,
    features: list[str],
    selected_features: list[str],
    seq_len: int,
    scaler=None,
    scaler_params: dict | None = None,
) -> pd.DataFrame:
    """Run sliding-window RNN + Fuzzy HVAC inference across a multi-row sensor DataFrame."""
    sel_idx = [features.index(f) for f in selected_features]
    X_scaled = scale_sensor_frame(raw_df, features, scaler, scaler_params)[:, sel_idx]
    n = len(X_scaled)
    if n < seq_len:
        raise ValueError(f"Input requires at least {seq_len} rows, received {n}.")

    windows = np.stack([X_scaled[i - seq_len + 1 : i + 1] for i in range(seq_len - 1, n)]).astype("float32")
    probas = model.predict(windows, verbose=0)
    preds = probas.argmax(axis=1)
    exp_occs = probas @ np.arange(probas.shape[1], dtype=float)

    tail_df = raw_df.iloc[seq_len - 1 :].reset_index(drop=True)
    co2_vals = tail_df["S5_CO2"].to_numpy(dtype=float)
    fzs = [fuzzy_decision(o, c) for o, c in zip(exp_occs, co2_vals)]

    out = pd.DataFrame(
        {
            "step": np.arange(seq_len - 1, n),
            "pred_class": preds.astype(int),
            "expected_occupancy": np.round(exp_occs, 3),
            "confidence": np.round(probas.max(axis=1), 4),
            "S1_Temp": tail_df["S1_Temp"].values,
            "S1_Light": tail_df["S1_Light"].values,
            "S1_Sound": tail_df["S1_Sound"].values,
            "S5_CO2": co2_vals,
            "hvac_score": [d["score"] for d in fzs],
            "hvac_label": [d["label"] for d in fzs],
        }
    )
    if "Date" in tail_df.columns and "Time" in tail_df.columns:
        out.insert(0, "timestamp", tail_df["Date"].astype(str) + " " + tail_df["Time"].astype(str))
    return out


def _validation_prediction_trend(model, bundle: dict, mask: np.ndarray, hp: dict, sensor_profile: dict) -> dict:
    selected_idx = np.flatnonzero(mask)
    feature_names = [bundle["features"][i] for i in selected_idx]
    strongest = max(feature_names, key=lambda name: sensor_profile[name]["score"])
    windows, _, ends = make_windows(
        bundle["X_va"][:, selected_idx], bundle["y_va"], bundle["sid_va"], int(hp["seq_len"]),
    )
    expected = model.predict(windows, verbose=0) @ np.arange(N_CLASSES, dtype=float)
    reading = bundle["va_df"][strongest].to_numpy(dtype=float)[ends]
    if np.ptp(reading) == 0 or np.ptp(expected) == 0:
        rho = None
    else:
        rho = float(pd.Series(reading).corr(pd.Series(expected), method="spearman"))
    return {"feature": strongest, "rho": rho, "n_windows": len(ends)}


def run_full_pipeline(
    fast_mode: bool = False,
    data_path: Path | str = DATA_PATH,
    artifacts_dir: Path | str = ARTIFACTS_DIR,
) -> dict:
    """Execute full hybrid pipeline (Preprocessing -> GA -> PSO -> Models A-E) and save artifacts."""
    from tensorflow.config.experimental import enable_op_determinism

    enable_op_determinism()
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    exp_cfg = get_experiment_config(fast_mode=fast_mode)

    print("=== 1. Loading & Preprocessing Dataset ===")
    df, features, profile = load_dataset(data_path)
    bundle = prepare_data_bundle(df, features, min_per_class=60)
    print(f"Loaded {profile['rows']} rows, {len(features)} features | N_BLOCKS={bundle['n_blocks']}")
    for split_name, info in bundle["split_summary"].items():
        print(f"  {split_name:5s}: n={info['n']:4d} | counts={info['counts']}")

    all_mask = np.ones(len(features), dtype=int)

    print("\n=== 2. Genetic Algorithm (Sensor Selection) ===")
    ga_summary, ga_variants, ga_revision = run_ga_revision(bundle, exp_cfg["ga_cfg"])
    deployed_ga_params = ga_variants[-1][1]
    ga_mask = np.array(ga_summary["best_chromosome"], dtype=int)
    selected_features = ga_summary["selected_features"]

    print("\n=== 3. PSO Hyperparameter Optimization (on GA-Selected Sensors -> Model D) ===")
    pso_ga_summary = run_pso_experiments(
        bundle, ga_mask, exp_cfg["pso_cfg"], PSO_PARAMS, label="PSO + RNN (GA sensors)", seed_offset=200, verbose=True
    )
    hp_opt = pso_ga_summary["best_hp"]

    print("\n=== 4. PSO Hyperparameter Optimization (on All Sensors -> Model C) ===")
    pso_all_summary = run_pso_experiments(
        bundle, all_mask, exp_cfg["pso_cfg"], PSO_PARAMS, label="PSO + RNN (All sensors)", seed_offset=300, verbose=True
    )
    hp_pso_all = pso_all_summary["best_hp"]

    print("\n=== 5. Matched Test Comparison (Models A, B, C, D, Dummy and GA Variants) ===")
    model_b = "B: GA + RNN"
    model_d = "D: GA + PSO + RNN"
    configs = {
        "A: Baseline RNN": (all_mask, DEFAULT_HP),
        model_b: (ga_mask, DEFAULT_HP),
        "C: PSO + RNN": (all_mask, hp_pso_all),
        model_d: (ga_mask, hp_opt),
    }
    variant_model_names = {}
    for variant, params, summary in ga_variants:
        if variant == ga_revision["deployed_variant"]:
            variant_model_names[variant] = model_b
        else:
            variant_model_names[variant] = variant
            configs[variant] = (np.asarray(summary["best_chromosome"], dtype=int), DEFAULT_HP)

    sensor_experiments = {}
    for modality, mask in modality_masks(features).items():
        for label, experiment_mask in [(f"Only {modality}", mask), (f"Without {modality}", 1 - mask)]:
            sensor_experiments[label] = experiment_mask
            configs[label] = (experiment_mask, DEFAULT_HP)

    # A valid longest window guarantees valid shorter windows at the same endpoint.
    common_ends = valid_window_ends(bundle["sid_te"], max(int(hp["seq_len"]) for _, hp in configs.values()))
    ga_revision["common_test_samples"] = len(common_ends)
    print(f"  Shared test endpoints: {len(common_ends)}", flush=True)

    metric_keys = ["accuracy", "precision", "recall", "f1_macro", "mae_cls", "mae_exp", "mape_cls", "mape_exp", "wape_cls"]

    comparison_rows = []
    comparison_num = []
    model_d_runs = []
    ga_seed_f1 = {}
    sensor_results = []
    ga_model_names = set(variant_model_names.values())

    for model_name, (mask, hp) in configs.items():
        seed_metrics = []
        print(f"  Training {model_name} across {len(exp_cfg['final_seeds'])} seeds (features={int(np.sum(mask))})...", flush=True)
        for s in exp_cfg["final_seeds"]:
            val_f1, mdl, hist = train_eval_rnn(bundle, mask, hp, exp_cfg["final_epochs"], seed=s, final=True)
            test_eval = evaluate_on_test(mdl, bundle, mask, hp, test_ends=common_ends)
            seed_metrics.append(test_eval["metrics"])
            print(f"    [Seed {s}] Macro-F1={test_eval['metrics']['f1_macro']:.4f}", flush=True)
            if model_name == model_d:
                model_d_runs.append(
                    {
                        "seed": int(s),
                        "val_f1": float(val_f1),
                        "val_loss": float(min(hist["val_loss"])),
                        "epochs_run": int(len(hist["loss"])),
                        "model": mdl,
                        "history": hist,
                        "test_eval": test_eval,
                    }
                )

        if model_name == "A: Baseline RNN":
            baseline_seed_f1 = np.array([m["f1_macro"] for m in seed_metrics])
        if model_name in sensor_experiments:
            differences = np.array([m["f1_macro"] for m in seed_metrics]) - baseline_seed_f1
            sensor_results.append({"experiment": model_name, "n_features": int(mask.sum()),
                "selected_features": [f for f, selected in zip(features, mask) if selected],
                "seed_f1": [m["f1_macro"] for m in seed_metrics],
                "f1_macro": float(np.mean([m["f1_macro"] for m in seed_metrics])),
                "f1_macro_std": float(np.std([m["f1_macro"] for m in seed_metrics])),
                "delta_vs_all_channels": float(differences.mean()),
                "paired_delta_std": float(differences.std())})
            continue
        if model_name in ga_model_names:
            ga_seed_f1[model_name] = [m["f1_macro"] for m in seed_metrics]
            if model_name != model_b:
                continue

        row_str = {"Model": model_name, "n_features": int(np.sum(mask))}
        row_num = {"Model": model_name, "n_features": int(np.sum(mask))}
        for k in metric_keys:
            vals = np.array([m[k] for m in seed_metrics], dtype=float)
            mean_v, std_v = float(np.nanmean(vals)), float(np.nanstd(vals))
            row_str[k] = f"{mean_v:.4f} ± {std_v:.4f}"
            row_num[k] = round(mean_v, 4)
            row_num[f"{k}_std"] = round(std_v, 4)
        comparison_rows.append(row_str)
        comparison_num.append(row_num)
        print(
            f"    -> Acc={row_num['accuracy']:.4f} | Prec={row_num['precision']:.4f} | "
            f"Rec={row_num['recall']:.4f} | Macro-F1={row_num['f1_macro']:.4f} | MAE(exp)={row_num['mae_exp']:.4f}"
        )

    ga_comparison = []
    for variant, params, summary in ga_variants:
        seed_f1 = ga_seed_f1[variant_model_names[variant]]
        ga_comparison.append({
            "variant": variant,
            "lambda": params["lam"],
            "beta": params["beta"],
            "gamma": params.get("gamma", 0),
            "n_features": len(summary["selected_features"]),
            "f1_macro": float(np.mean(seed_f1)),
            "f1_macro_std": float(np.std(seed_f1)),
            "selected_features": summary["selected_features"],
            "seed_f1": seed_f1,
        })
    ga_revision["comparison"] = ga_comparison
    ga_revision["sensor_experiments"] = sensor_results

    # Dummy majority baseline
    maj_class = int(np.bincount(bundle["y_tr"]).argmax())
    yt_dummy = bundle["y_te"][common_ends]
    dummy_m = compute_all_metrics(
        yt_dummy, np.full_like(yt_dummy, maj_class), np.full(len(yt_dummy), float(maj_class))
    )
    comparison_rows.append(
        {"Model": f"Dummy (Always {maj_class})", "n_features": 0, **{k: f"{dummy_m[k]:.4f}" for k in metric_keys}}
    )
    comparison_num.append(
        {
            "Model": f"Dummy (Always {maj_class})",
            "n_features": 0,
            **{k: round(float(dummy_m[k]), 4) for k in metric_keys},
            **{f"{k}_std": 0.0 for k in metric_keys},
        }
    )

    # Select best Model D strictly by validation macro-F1 (tie-break by min val_loss)
    best_d = sorted(model_d_runs, key=lambda r: (-r["val_f1"], r["val_loss"]))[0]
    final_model = best_d["model"]
    best_test = best_d["test_eval"]
    print(
        f"\n=== 6. Best Model D Selected (seed={best_d['seed']}, val_f1={best_d['val_f1']:.4f}, "
        f"test_acc={best_test['metrics']['accuracy']:.4f}, test_f1={best_test['metrics']['f1_macro']:.4f}) ==="
    )
    ga_revision["prediction_trend"] = _validation_prediction_trend(
        final_model, bundle, ga_mask, hp_opt, ga_revision["sensor_profile"],
    )

    print("\n=== 7. Evaluating Model E (GA + PSO + RNN + Fuzzy Mamdani HVAC) ===")
    ends = best_test["ends"]
    co2_test = bundle["te_df"]["S5_CO2"].to_numpy(dtype=float)[ends]
    model_e = evaluate_fuzzy_hvac(best_test["y_true"], best_test["exp_occ"], co2_test)
    print(f"  Model E metrics: {model_e['metrics']}")

    # Consistency check on hybrid_predict_window
    seq_len = int(hp_opt["seq_len"])
    consistency_ok = True
    for j in [0, len(ends) // 3, len(ends) // 2, len(ends) - 1]:
        e = int(ends[j])
        w_df = bundle["te_df"].iloc[e - seq_len + 1 : e + 1]
        out_w = hybrid_predict_window(w_df, final_model, features, selected_features, seq_len, scaler=bundle["scaler"])
        if out_w["pred_class"] != int(best_test["y_pred"][j]) or out_w["hvac"]["label"] != model_e["hvac_labels"][j]:
            consistency_ok = False
    print(f"  End-to-end consistency check: {'PASSED' if consistency_ok else 'FAILED'}")

    print("\n=== 8. Saving Artifacts ===")
    final_model.save(artifacts_dir / "model_final.keras")
    # Also save portable raw NumPy weight arrays for cross-version resilience
    np.savez(artifacts_dir / "model_weights.npz", *final_model.get_weights())
    joblib.dump(bundle["scaler"], artifacts_dir / "scaler.joblib")
    with open(artifacts_dir / "scaler_params.json", "w", encoding="utf-8") as f:
        json.dump(bundle["scaler_params"], f, indent=2)

    df.drop(columns=["datetime"]).to_csv(artifacts_dir / "data_clean.csv", index=False)
    bundle["te_df"][["Date", "Time"] + features].head(300).to_csv(artifacts_dir / "sample_input.csv", index=False)

    test_pred_df = pd.DataFrame(
        {
            "datetime": bundle["te_df"]["datetime"].astype(str).values[ends],
            "actual": best_test["y_true"],
            "predicted": best_test["y_pred"],
            "expected_occupancy": np.round(best_test["exp_occ"], 3),
            "S1_Temp": bundle["te_df"]["S1_Temp"].values[ends],
            "S1_Light": bundle["te_df"]["S1_Light"].values[ends],
            "S1_Sound": bundle["te_df"]["S1_Sound"].values[ends],
            "S5_CO2": co2_test,
            "hvac_score": model_e["hvac_scores"],
            "hvac_label": model_e["hvac_labels"],
            **{f"p_{k}": np.round(best_test["proba"][:, k], 4) for k in range(N_CLASSES)},
        }
    )
    test_pred_df.to_csv(artifacts_dir / "test_predictions.csv", index=False)

    results_payload = _to_python(
        {
            "project_info": PROJECT_INFO,
            "fast_mode": exp_cfg["fast_mode"],
            "experiment_config": exp_cfg,
            "dataset_profile": profile,
            "features": features,
            "selected": selected_features,
            "target": bundle["target"],
            "class_names": CLASS_NAMES,
            "n_blocks": bundle["n_blocks"],
            "pure_split_diagnostic": bundle["pure_split_diagnostic"],
            "split_summary": bundle["split_summary"],
            "class_weight": bundle["class_weight"],
            "default_hp": DEFAULT_HP,
            "final_hp": hp_opt,
            "pso_all_hp": hp_pso_all,
            "ga_cfg": exp_cfg["ga_cfg"],
            "ga_params": deployed_ga_params,
            "ga_revision": ga_revision,
            "ga_summary": {
                "best_fitness": ga_summary["best_fitness"],
                "mean_fitness": ga_summary["mean_fitness"],
                "std_fitness": ga_summary["std_fitness"],
                "best_chromosome": ga_summary["best_chromosome"],
                "feature_frequency": ga_summary["feature_frequency"],
            },
            "ga_runs": ga_summary["runs"],
            "pso_cfg": exp_cfg["pso_cfg"],
            "pso_params": PSO_PARAMS,
            "pso_bounds": PSO_BOUNDS.tolist(),
            "pso_space_spec": PSO_SPACE_SPEC,
            "pso_ga_summary": {
                "best_fitness": pso_ga_summary["best_fitness"],
                "mean_fitness": pso_ga_summary["mean_fitness"],
                "std_fitness": pso_ga_summary["std_fitness"],
                "best_hp": pso_ga_summary["best_hp"],
            },
            "pso_ga_runs": pso_ga_summary["runs"],
            "pso_all_summary": {
                "best_fitness": pso_all_summary["best_fitness"],
                "mean_fitness": pso_all_summary["mean_fitness"],
                "std_fitness": pso_all_summary["std_fitness"],
                "best_hp": pso_all_summary["best_hp"],
            },
            "pso_all_runs": pso_all_summary["runs"],
            "model_d_seed_table": [
                {
                    "seed": r["seed"],
                    "epochs_run": r["epochs_run"],
                    "val_f1": round(r["val_f1"], 4),
                    "val_loss": round(r["val_loss"], 4),
                    "test_accuracy": round(r["test_eval"]["metrics"]["accuracy"], 4),
                    "test_f1_macro": round(r["test_eval"]["metrics"]["f1_macro"], 4),
                }
                for r in model_d_runs
            ],
            "best_seed": best_d["seed"],
            "best_val_f1": round(best_d["val_f1"], 4),
            "model_architecture": {
                "total_params": int(final_model.count_params()),
                "layers": [
                    {"name": layer.name, "type": layer.__class__.__name__, "output_shape": str(layer.output.shape), "params": int(layer.count_params())}
                    for layer in final_model.layers
                ],
            },
            "history": best_d["history"],
            "test_metrics": best_test["metrics"],
            "confusion": best_test["confusion_matrix"],
            "classification_report": best_test["classification_report"],
            "mape_per_class": best_test["per_class_error"],
            "comparison": comparison_rows,
            "comparison_num": comparison_num,
            "model_e": model_e["metrics"],
            "model_e_per_occ": model_e["per_occ_stats"],
            "model_e_crosstab": model_e["crosstab"],
            "consistency_ok": consistency_ok,
        }
    )

    with open(artifacts_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    print(f"Saved artifacts to {artifacts_dir}")
    return results_payload
