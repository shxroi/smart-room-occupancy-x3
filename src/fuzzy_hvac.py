"""Mamdani Fuzzy Inference System (FIS) for Smart HVAC Recommendation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def trimf(x: np.ndarray | float, a: float, b: float, c: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.maximum(np.minimum((x - a) / (b - a + 1e-9), (c - x) / (c - b + 1e-9)), 0.0)


def trapmf(x: np.ndarray | float, a: float, b: float, c: float, d: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.maximum(
        np.minimum(np.minimum((x - a) / (b - a + 1e-9), 1.0), (d - x) / (d - c + 1e-9)),
        0.0,
    )


# Universes of discourse
OCC_U = np.linspace(0.0, 3.0, 301)       # Input 1: Estimated occupancy (persons)
CO2_U = np.linspace(300.0, 1500.0, 601)  # Input 2: CO2 concentration (ppm)
OUT_U = np.linspace(0.0, 100.0, 1001)    # Output : HVAC intensity score (0-100)

# Membership functions
OCC_MF = {
    "Low": lambda x: trapmf(x, -1.0, 0.0, 0.4, 1.2),
    "Medium": lambda x: trimf(x, 0.6, 1.5, 2.4),
    "High": lambda x: trapmf(x, 1.8, 2.6, 3.0, 4.0),
}

CO2_MF = {
    "Normal": lambda x: trapmf(x, 0.0, 300.0, 450.0, 650.0),
    "Elevated": lambda x: trimf(x, 500.0, 750.0, 1000.0),
    "High": lambda x: trapmf(x, 850.0, 1100.0, 1600.0, 1700.0),
}

OUT_MF = {
    "Minimum": lambda x: trapmf(x, -1.0, 0.0, 10.0, 30.0),
    "Low": lambda x: trimf(x, 15.0, 35.0, 55.0),
    "Medium": lambda x: trimf(x, 40.0, 60.0, 80.0),
    "High": lambda x: trapmf(x, 65.0, 85.0, 100.0, 101.0),
}

HVAC_ORDER = ["Minimum", "Low", "Medium", "High"]

HVAC_GUIDANCE = {
    "Minimum": {
        "fan_speed": "15% – 25% (Eco / Standby)",
        "setpoint": "26.0 – 27.0 °C",
        "action": "Room empty or very low demand with fresh air. Maintain energy-saving standby ventilation.",
        "color": "#10B981",
    },
    "Low": {
        "fan_speed": "35% – 50% (Light Comfort)",
        "setpoint": "24.5 – 25.5 °C",
        "action": "Low occupancy or mildly elevated CO2. Run gentle cooling and baseline fresh-air intake.",
        "color": "#3B82F6",
    },
    "Medium": {
        "fan_speed": "55% – 75% (Standard Active)",
        "setpoint": "23.0 – 24.0 °C",
        "action": "Moderate occupancy or rising CO2. Activate balanced cooling and active ventilation.",
        "color": "#F59E0B",
    },
    "High": {
        "fan_speed": "80% – 100% (Full Purge & Cooling)",
        "setpoint": "21.5 – 22.5 °C",
        "action": "High occupancy and/or high CO2 concentration. Maximize cooling and fresh-air exchange immediately.",
        "color": "#EF4444",
    },
}

# Complete 3x3 Mamdani Rule Base: (IF Occupancy, AND CO2, THEN HVAC)
RULES = [
    ("Low", "Normal", "Minimum"),
    ("Low", "Elevated", "Low"),
    ("Low", "High", "Medium"),
    ("Medium", "Normal", "Low"),
    ("Medium", "Elevated", "Medium"),
    ("Medium", "High", "High"),
    ("High", "Normal", "Medium"),
    ("High", "Elevated", "High"),
    ("High", "High", "High"),
]


def fuzzify(occupancy: float, co2: float) -> tuple[dict[str, float], dict[str, float]]:
    """Compute membership degrees for crisp occupancy and CO2 inputs."""
    occ = float(np.clip(occupancy, 0.0, 3.0))
    co2_val = float(np.clip(co2, 300.0, 1500.0))
    mu_occ = {k: float(fn(occ)) for k, fn in OCC_MF.items()}
    mu_co2 = {k: float(fn(co2_val)) for k, fn in CO2_MF.items()}
    return mu_occ, mu_co2


def fuzzy_decision(occupancy: float, co2: float) -> dict:
    """Run Mamdani inference (min implication, max aggregation, centroid defuzzification)."""
    mu_occ, mu_co2 = fuzzify(occupancy, co2)
    agg = np.zeros_like(OUT_U)
    fired = []

    for occ_term, co2_term, out_term in RULES:
        strength = min(mu_occ[occ_term], mu_co2[co2_term])
        if strength > 0.0:
            fired.append(
                {
                    "if_occupancy": occ_term,
                    "and_co2": co2_term,
                    "then_hvac": out_term,
                    "strength": round(float(strength), 4),
                }
            )
            agg = np.maximum(agg, np.minimum(strength, OUT_MF[out_term](OUT_U)))

    denom = float(agg.sum())
    score = float((OUT_U * agg).sum() / denom) if denom > 0.0 else 0.0
    label = max(OUT_MF, key=lambda k: float(OUT_MF[k](score)))

    return {
        "score": round(score, 2),
        "label": label,
        "guidance": HVAC_GUIDANCE[label],
        "fired": fired,
        "aggregate": agg,
        "mu_occ": {k: round(v, 4) for k, v in mu_occ.items()},
        "mu_co2": {k: round(v, 4) for k, v in mu_co2.items()},
    }


def evaluate_fuzzy_hvac(y_true: np.ndarray, exp_occ: np.ndarray, co2_values: np.ndarray) -> dict:
    """Evaluate Model E (RNN + Fuzzy HVAC) against reference HVAC decisions computed from true occupancy."""
    fz_pred = [fuzzy_decision(o, c) for o, c in zip(exp_occ, co2_values)]
    fz_ref = [fuzzy_decision(float(a), c) for a, c in zip(y_true, co2_values)]

    res_df = pd.DataFrame(
        {
            "actual_occ": y_true,
            "exp_occ": exp_occ,
            "co2": co2_values,
            "hvac_score": [d["score"] for d in fz_pred],
            "hvac_label": [d["label"] for d in fz_pred],
            "hvac_score_ref": [d["score"] for d in fz_ref],
            "hvac_label_ref": [d["label"] for d in fz_ref],
        }
    )

    order_map = {k: i for i, k in enumerate(HVAC_ORDER)}
    pred_lv = res_df["hvac_label"].map(order_map)
    ref_lv = res_df["hvac_label_ref"].map(order_map)
    gap = (pred_lv - ref_lv).abs()

    per_occ_stats = (
        res_df.groupby("actual_occ")["hvac_score"]
        .agg(["count", "mean", "std"])
        .round(2)
        .reset_index()
    )
    means = per_occ_stats["mean"].values
    monotonic = bool(np.all(np.diff(means) > 0)) if len(means) > 1 else False

    crosstab = pd.crosstab(res_df["actual_occ"], res_df["hvac_label"]).reindex(
        columns=HVAC_ORDER, fill_value=0
    )

    return {
        "metrics": {
            "label_agreement_pct": round(float((res_df["hvac_label"] == res_df["hvac_label_ref"]).mean() * 100.0), 2),
            "within_one_level_pct": round(float((gap <= 1).mean() * 100.0), 2),
            "score_mae": round(float((res_df["hvac_score"] - res_df["hvac_score_ref"]).abs().mean()), 2),
            "under_provision_pct": round(float((pred_lv < ref_lv).mean() * 100.0), 2),
            "over_provision_pct": round(float((pred_lv > ref_lv).mean() * 100.0), 2),
            "monotonic": monotonic,
        },
        "per_occ_stats": per_occ_stats.to_dict(orient="records"),
        "crosstab": {
            "index": [int(i) for i in crosstab.index.tolist()],
            "columns": HVAC_ORDER,
            "values": crosstab.values.tolist(),
        },
        "hvac_scores": res_df["hvac_score"].tolist(),
        "hvac_labels": res_df["hvac_label"].tolist(),
    }
