"""Training-only sensor relevance and redundancy for heterogeneous channels."""

import numpy as np
from sklearn.feature_selection import mutual_info_classif

CHARACTERISTICS = {
    "Temp": ("Temperature", "°C", "Continuous; slow thermal response"),
    "Light": ("Light", "lux", "Measured intensity; lighting and daylight affect readings"),
    "Sound": ("Sound", "V", "Analog microphone amplitude; activity can be intermittent"),
    "CO2": ("CO2", "ppm", "Concentration; accumulation and ventilation cause delayed response"),
    "CO2_Slope": ("CO2 slope", "dataset units", "Signed rate of change; can rise or fall"),
    "PIR": ("PIR motion", "0/1", "Discrete motion detection; still occupants may not trigger motion"),
}


def characterize_sensors(bundle: dict) -> dict:
    """Estimate I(channel; occupancy)/H(occupancy), preserving measured values.

    PIR uses the discrete estimator; other measured channels use the continuous
    nearest-neighbor estimator. No increasing-with-occupancy assumption is made.
    Relevance is empirical association, not a physical law or causal importance.
    """
    features = bundle["features"]
    frame = bundle["tr_df"][features]
    y = np.asarray(bundle["y_tr"])
    discrete = np.array([f.endswith("_PIR") for f in features])
    x = frame.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Sensor characteristics require finite training readings.")
    if any(not np.isin(x[:, i], [0, 1]).all() for i in np.flatnonzero(discrete)):
        raise ValueError("PIR readings must be motion states 0 or 1.")
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    entropy = float(-(p * np.log(p)).sum())
    mi = mutual_info_classif(x, y, discrete_features=discrete, random_state=42)
    constant = np.ptp(x, axis=0) == 0
    mi[constant] = 0
    scores = np.clip(mi / entropy, 0, 1) if entropy > 0 else np.zeros(len(features))
    # Rank correlation is scale invariant and handles binary/continuous pairs.
    redundancy = frame.corr(method="spearman").abs().fillna(0).to_numpy(copy=True)
    np.fill_diagonal(redundancy, 0)
    rows = []
    for i, feature in enumerate(features):
        kind = feature.split("_", 1)[1]
        name, unit, behavior = CHARACTERISTICS[kind]
        rows.append({"feature": feature, "modality": name, "unit": unit,
                     "behavior": behavior, "estimator": "discrete" if discrete[i] else "continuous",
                     "min": float(x[:, i].min()), "max": float(x[:, i].max()),
                     "relevance": float(scores[i])})
    return {"features": features, "rows": rows, "scores": scores.tolist(),
            "redundancy": redundancy.tolist(), "label_entropy": entropy}


def fitness_components(mask, val_f1, params, scores=None, redundancy=None) -> dict:
    selected = np.flatnonzero(mask)
    if not len(selected):
        raise ValueError("At least one channel must be selected.")
    relevance = float(np.asarray(scores)[selected].mean()) if scores is not None else 0.0
    overlap = 0.0
    if redundancy is not None and len(selected) > 1:
        pairs = np.asarray(redundancy)[np.ix_(selected, selected)]
        overlap = float(pairs[np.triu_indices(len(selected), 1)].mean())
    penalty = params["lam"] * len(selected) / len(mask)
    bonus = params.get("beta", 0) * relevance
    redundancy_penalty = params.get("gamma", 0) * overlap
    return {"val_f1": float(val_f1), "size_penalty": penalty, "relevance_bonus": bonus,
            "redundancy_penalty": redundancy_penalty,
            "fitness": float(val_f1 - penalty + bonus - redundancy_penalty)}


def modality_masks(features):
    """Separate each measured characteristic, including CO₂ level and slope."""
    return {label: np.array([f.split("_", 1)[1] == kind for f in features], dtype=int)
            for kind, (label, _, _) in CHARACTERISTICS.items()
            if any(f.split("_", 1)[1] == kind for f in features)}
