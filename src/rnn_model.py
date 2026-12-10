"""SimpleRNN architecture, training routine, and classification/error evaluation metrics."""

from __future__ import annotations

import os
import random
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_fscore_support,
)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .config import N_CLASSES, SEED
from .preprocessing import make_windows


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def build_rnn(
    n_feat: int,
    seq_len: int,
    units: int,
    dropout: float,
    lr: float,
    n_classes: int = N_CLASSES,
) -> keras.Model:
    """Build a SimpleRNN classifier for multi-class room occupancy estimation."""
    model = keras.Sequential(
        [
            layers.Input(shape=(seq_len, n_feat)),
            layers.SimpleRNN(int(units)),
            layers.Dropout(float(dropout)),
            layers.Dense(max(8, int(units) // 2), activation="relu"),
            layers.Dense(n_classes, activation="softmax"),
        ],
        name="smart_room_occupancy_rnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=float(lr)),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_eval_rnn(
    data_bundle: dict,
    mask: np.ndarray | list[int],
    hp: dict,
    epochs: int,
    seed: int = SEED,
    final: bool = False,
) -> tuple[float, keras.Model | None, dict | None]:
    """Train SimpleRNN on selected sensor mask and return (val_macro_f1, model, history_dict)."""
    idx = np.where(np.asarray(mask).astype(bool))[0]
    if len(idx) == 0:
        return 0.0, None, None

    keras.backend.clear_session()
    set_seed(seed)

    seq_len = int(hp["seq_len"])
    Xa, ya, _ = make_windows(data_bundle["X_tr"][:, idx], data_bundle["y_tr"], data_bundle["sid_tr"], seq_len)
    Xv, yv, _ = make_windows(data_bundle["X_va"][:, idx], data_bundle["y_va"], data_bundle["sid_va"], seq_len)

    model = build_rnn(
        n_feat=len(idx),
        seq_len=seq_len,
        units=int(hp["units"]),
        dropout=float(hp["dropout"]),
        lr=float(hp["lr"]),
    )

    callbacks = []
    if final:
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=8,
                restore_best_weights=True,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=4,
                min_lr=1e-5,
            ),
        ]

    hist = model.fit(
        Xa,
        ya,
        validation_data=(Xv, yv),
        epochs=int(epochs),
        batch_size=int(hp["batch"]),
        class_weight=data_bundle["class_weight"],
        verbose=0,
        callbacks=callbacks,
    )

    pv = model.predict(Xv, verbose=0).argmax(axis=1)
    val_f1 = float(f1_score(yv, pv, average="macro", labels=list(range(N_CLASSES)), zero_division=0))
    history_dict = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    return val_f1, model, history_dict


def mape_nonzero(y_true: np.ndarray, y_hat: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_hat = np.asarray(y_hat, dtype=float)
    mask = y_true > 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs(y_true[mask] - y_hat[mask]) / y_true[mask]) * 100.0)


def wape(y_true: np.ndarray, y_hat: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_hat = np.asarray(y_hat, dtype=float)
    return float(np.abs(y_true - y_hat).sum() / max(np.abs(y_true).sum(), 1e-9) * 100.0)


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray, exp_occ: np.ndarray) -> dict:
    """Compute macro classification metrics and occupant-count estimation errors."""
    prec, rec, f1_m, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", labels=list(range(N_CLASSES)), zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(prec),
        "recall": float(rec),
        "f1_macro": float(f1_m),
        "mae_cls": float(mean_absolute_error(y_true, y_pred)),
        "mae_exp": float(mean_absolute_error(y_true, exp_occ)),
        "mape_cls": mape_nonzero(y_true, y_pred),
        "mape_exp": mape_nonzero(y_true, exp_occ),
        "wape_cls": wape(y_true, y_pred),
    }


def compute_per_class_error(y_true: np.ndarray, y_pred: np.ndarray, exp_occ: np.ndarray) -> dict:
    """Compute per-class support, MAE, and MAPE (for occupancy > 0)."""
    out = {}
    for cls in range(N_CLASSES):
        m = y_true == cls
        n_cls = int(m.sum())
        if n_cls == 0:
            out[str(cls)] = {"support": 0, "mae_cls": None, "mae_exp": None, "mape_cls_pct": None, "mape_exp_pct": None}
            continue
        mae_c = float(mean_absolute_error(y_true[m], y_pred[m]))
        mae_e = float(mean_absolute_error(y_true[m], exp_occ[m]))
        mape_c = float(np.mean(np.abs(y_true[m] - y_pred[m]) / cls) * 100.0) if cls > 0 else None
        mape_e = float(np.mean(np.abs(y_true[m] - exp_occ[m]) / cls) * 100.0) if cls > 0 else None
        out[str(cls)] = {
            "support": n_cls,
            "mae_cls": round(mae_c, 4),
            "mae_exp": round(mae_e, 4),
            "mape_cls_pct": round(mape_c, 2) if mape_c is not None else None,
            "mape_exp_pct": round(mape_e, 2) if mape_e is not None else None,
        }
    return out


def evaluate_on_test(
    model: keras.Model,
    data_bundle: dict,
    mask: np.ndarray | list[int],
    hp: dict,
    *,
    test_ends: np.ndarray | None = None,
) -> dict:
    """Evaluate a trained SimpleRNN on the held-out test set."""
    idx = np.where(np.asarray(mask).astype(bool))[0]
    seq_len = int(hp["seq_len"])
    Xt, yt, ends = make_windows(
        data_bundle["X_te"][:, idx], data_bundle["y_te"], data_bundle["sid_te"], seq_len, ends=test_ends,
    )
    proba = model.predict(Xt, verbose=0)
    pred = proba.argmax(axis=1)
    exp_occ = proba @ np.arange(N_CLASSES, dtype=float)

    metrics = compute_all_metrics(yt, pred, exp_occ)
    cm = confusion_matrix(yt, pred, labels=list(range(N_CLASSES)))
    cls_report = classification_report(
        yt, pred, labels=list(range(N_CLASSES)), zero_division=0, output_dict=True
    )
    per_class_err = compute_per_class_error(yt, pred, exp_occ)

    return {
        "metrics": metrics,
        "y_true": yt,
        "y_pred": pred,
        "proba": proba,
        "exp_occ": exp_occ,
        "ends": ends,
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "per_class_error": per_class_err,
    }
