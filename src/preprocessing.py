"""Data loading, exploratory diagnostics, gap-aware blocked chronological split, and scaling."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from .config import DATA_PATH, N_CLASSES, TARGET


def load_dataset(csv_path: Path | str = DATA_PATH) -> tuple[pd.DataFrame, list[str], dict]:
    """Load and chronologically sort the Room Occupancy Estimation dataset."""
    csv_path = Path(csv_path)
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=864)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)

    df["datetime"] = pd.to_datetime(df["Date"].astype(str) + " " + df["Time"].astype(str))
    df = df.sort_values("datetime").reset_index(drop=True)

    features = [c for c in df.columns if c not in ["Date", "Time", "datetime", TARGET]]
    assert set(df[TARGET].unique()) <= set(range(N_CLASSES)), "Unexpected occupancy label outside 0..3"

    dt = df["datetime"].diff().dt.total_seconds().dropna()
    vc = df[TARGET].value_counts().sort_index()
    profile = {
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "n_features": int(len(features)),
        "start_time": str(df["datetime"].min()),
        "end_time": str(df["datetime"].max()),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_timestamps": int(df["datetime"].duplicated().sum()),
        "identical_sensor_rows": int(df.duplicated(subset=features + [TARGET]).sum()),
        "median_interval_sec": float(dt.median()),
        "max_gap_sec": float(dt.max()),
        "gaps_over_5min": int((dt > 300).sum()),
        "imbalance_ratio": float(vc.max() / vc.min()),
        "class_distribution": {int(k): int(v) for k, v in vc.items()},
    }
    return df, features, profile


def blocked_segments(n: int, n_blocks: int, ratios: tuple[float, float, float] = (0.70, 0.15, 0.15)) -> dict:
    """Partition [0, n) into n_blocks contiguous chronological blocks, each split train/val/test."""
    edges = np.linspace(0, n, n_blocks + 1).astype(int)
    segs = {"train": [], "val": [], "test": []}
    for a, b in zip(edges[:-1], edges[1:]):
        m = b - a
        c1 = a + int(ratios[0] * m)
        c2 = a + int((ratios[0] + ratios[1]) * m)
        segs["train"].append((a, c1))
        segs["val"].append((c1, c2))
        segs["test"].append((c2, b))
    return segs


def _segments_to_indices(seg_list: list[tuple[int, int]], gap_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.concatenate([np.arange(a, b) for a, b in seg_list])
    block_sid = np.concatenate([np.full(b - a, k, dtype=int) for k, (a, b) in enumerate(seg_list)])
    # Combine block ID and continuous-recording gap ID so RNN windows never cross either boundary
    sid = block_sid * 100 + gap_ids[idx]
    return idx, sid


def valid_window_ends(sid: np.ndarray, seq_len: int) -> np.ndarray:
    """Find window endpoints inside a single continuous segment."""
    ends = np.arange(seq_len - 1, len(sid))
    return ends[sid[ends - (seq_len - 1)] == sid[ends]]


def make_windows(
    X: np.ndarray, y: np.ndarray, sid: np.ndarray, seq_len: int, *, ends: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sliding windows at valid endpoints or a shared subset of them."""
    if ends is None:
        ends = valid_window_ends(sid, seq_len)
    elif np.any(ends < seq_len - 1) or np.any(ends >= len(sid)) or np.any(sid[ends - seq_len + 1] != sid[ends]):
        raise ValueError("Requested window endpoints must stay within continuous segments.")
    xs = np.stack([X[e - seq_len + 1 : e + 1] for e in ends]).astype("float32")
    return xs, y[ends], ends


def prepare_data_bundle(
    df: pd.DataFrame,
    features: list[str],
    min_per_class: int = 60,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict:
    """Execute gap-aware blocked chronological split, train-only StandardScaler, and class weights."""
    n = len(df)
    y_all = df[TARGET].values.astype(int)
    gap_ids = (df["datetime"].diff().dt.total_seconds().fillna(0) > 300).cumsum().values.astype(int)

    # 1. Pure chronological diagnostic (to justify blocked chronological split)
    j1, j2 = int(ratios[0] * n), int((ratios[0] + ratios[1]) * n)
    pure_diag = {}
    for split_name, part in [("train", df.iloc[:j1]), ("val", df.iloc[j1:j2]), ("test", df.iloc[j2:])]:
        pure_diag[split_name] = {
            "n": int(len(part)),
            "counts": {int(k): int(v) for k, v in part[TARGET].value_counts().sort_index().items()},
            "proportions": {int(k): round(float(v), 4) for k, v in part[TARGET].value_counts(normalize=True).sort_index().items()},
        }

    # 2. Select smallest n_blocks ensuring >= min_per_class samples for every class in train/val/test
    candidate_blocks = [16, 20, 24, 30, 32, 36, 40, 48]
    chosen_blocks = None
    for nb in candidate_blocks:
        segs = blocked_segments(n, nb, ratios)
        ok = True
        for part_name in ("train", "val", "test"):
            idx, _ = _segments_to_indices(segs[part_name], gap_ids)
            counts = np.bincount(y_all[idx], minlength=N_CLASSES)
            if not (counts >= min_per_class).all():
                ok = False
                break
        if ok:
            chosen_blocks = nb
            break

    if chosen_blocks is None:
        chosen_blocks = 36

    segs = blocked_segments(n, chosen_blocks, ratios)
    (idx_tr, sid_tr), (idx_va, sid_va), (idx_te, sid_te) = [
        _segments_to_indices(segs[p], gap_ids) for p in ("train", "val", "test")
    ]

    tr_df = df.iloc[idx_tr].reset_index(drop=True)
    va_df = df.iloc[idx_va].reset_index(drop=True)
    te_df = df.iloc[idx_te].reset_index(drop=True)

    y_tr = tr_df[TARGET].values.astype(int)
    y_va = va_df[TARGET].values.astype(int)
    y_te = te_df[TARGET].values.astype(int)

    # Fit scaler strictly on training split to avoid any data leakage
    scaler = StandardScaler().fit(tr_df[features])
    X_tr = scaler.transform(tr_df[features])
    X_va = scaler.transform(va_df[features])
    X_te = scaler.transform(te_df[features])

    cw_arr = compute_class_weight("balanced", classes=np.arange(N_CLASSES), y=y_tr)
    class_weight = {int(c): float(w) for c, w in zip(np.arange(N_CLASSES), cw_arr)}

    split_summary = {}
    for split_name, part in [("train", tr_df), ("val", va_df), ("test", te_df)]:
        split_summary[split_name] = {
            "n": int(len(part)),
            "counts": {int(k): int(v) for k, v in part[TARGET].value_counts().sort_index().items()},
            "proportions": {int(k): round(float(v), 4) for k, v in part[TARGET].value_counts(normalize=True).sort_index().items()},
        }

    return {
        "df": df,
        "features": features,
        "target": TARGET,
        "n_blocks": int(chosen_blocks),
        "pure_split_diagnostic": pure_diag,
        "split_summary": split_summary,
        "tr_df": tr_df,
        "va_df": va_df,
        "te_df": te_df,
        "X_tr": X_tr,
        "X_va": X_va,
        "X_te": X_te,
        "y_tr": y_tr,
        "y_va": y_va,
        "y_te": y_te,
        "sid_tr": sid_tr,
        "sid_va": sid_va,
        "sid_te": sid_te,
        "scaler": scaler,
        "scaler_params": {
            "features": features,
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
        },
        "class_weight": class_weight,
    }
