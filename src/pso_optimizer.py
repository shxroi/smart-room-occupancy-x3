"""Particle Swarm Optimization (PSO) for SimpleRNN hyperparameter tuning."""

from __future__ import annotations

import numpy as np

from .config import PSO_BATCHES, PSO_BOUNDS, PSO_PARAMS
from .rnn_model import train_eval_rnn


def decode_particle(pos: np.ndarray) -> dict:
    """Decode continuous 5D particle vector into concrete RNN hyperparameters."""
    batch_idx = int(np.clip(np.floor(pos[4]), 0, len(PSO_BATCHES) - 1))
    return {
        "lr": float(10.0 ** pos[0]),
        "units": int(round(pos[1])),
        "dropout": round(float(pos[2]), 4),
        "seq_len": int(round(pos[3])),
        "batch": int(PSO_BATCHES[batch_idx]),
    }


def init_swarm(swarm_size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = PSO_BOUNDS[:, 0], PSO_BOUNDS[:, 1]
    pos = rng.uniform(lo, hi, size=(swarm_size, len(PSO_BOUNDS)))
    vel = rng.uniform(-(hi - lo), hi - lo, size=pos.shape) * 0.1
    return pos, vel


def _update_swarm(
    pos: np.ndarray,
    vel: np.ndarray,
    pbest: np.ndarray,
    gbest: np.ndarray,
    pso_params: dict,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = PSO_BOUNDS[:, 0], PSO_BOUNDS[:, 1]
    r1 = rng.random(pos.shape)
    r2 = rng.random(pos.shape)
    vel = (
        pso_params["w"] * vel
        + pso_params["c1"] * r1 * (pbest - pos)
        + pso_params["c2"] * r2 * (gbest - pos)
    )
    v_max = 0.3 * (hi - lo)
    vel = np.clip(vel, -v_max, v_max)
    pos = np.clip(pos + vel, lo, hi)
    return pos, vel


def run_single_pso(
    data_bundle: dict,
    mask: np.ndarray | list[int],
    pso_cfg: dict,
    pso_params: dict = PSO_PARAMS,
    seed: int = 200,
) -> dict:
    """Execute one independent PSO trial optimizing validation macro-F1."""
    rng = np.random.default_rng(seed)
    cache: dict[tuple, float] = {}

    def evaluate_particle(p: np.ndarray) -> float:
        hp = decode_particle(p)
        key = (round(hp["lr"], 6), hp["units"], round(hp["dropout"], 3), hp["seq_len"], hp["batch"])
        if key not in cache:
            cache[key] = train_eval_rnn(data_bundle, mask, hp, pso_cfg["epochs"], seed=42)[0]
        return cache[key]

    pos, vel = init_swarm(pso_cfg["swarm"], rng)
    pbest = pos.copy()
    pbest_f = np.array([evaluate_particle(p) for p in pos], dtype=float)

    g_idx = int(pbest_f.argmax())
    gbest = pbest[g_idx].copy()
    gbest_f = float(pbest_f[g_idx])
    hist = [gbest_f]
    stall = 0
    stopped_iter = 1

    for it in range(pso_cfg["iters"] - 1):
        pos, vel = _update_swarm(pos, vel, pbest, gbest, pso_params, rng)
        fits = np.array([evaluate_particle(p) for p in pos], dtype=float)
        improved = fits > pbest_f
        pbest[improved] = pos[improved]
        pbest_f[improved] = fits[improved]

        prev_gbest = gbest_f
        if float(pbest_f.max()) > gbest_f:
            g_idx = int(pbest_f.argmax())
            gbest_f = float(pbest_f[g_idx])
            gbest = pbest[g_idx].copy()

        hist.append(gbest_f)
        stopped_iter = it + 2
        stall = 0 if gbest_f > prev_gbest + pso_params["min_delta"] else stall + 1
        if stall >= pso_cfg["patience"]:
            break

    while len(hist) < pso_cfg["iters"]:
        hist.append(hist[-1])

    return {
        "seed": int(seed),
        "hp": decode_particle(gbest),
        "fitness": float(gbest_f),
        "hist": hist,
        "stopped_iter": int(stopped_iter),
        "unique_evaluated": int(len(cache)),
    }


def run_pso_experiments(
    data_bundle: dict,
    mask: np.ndarray | list[int],
    pso_cfg: dict,
    pso_params: dict = PSO_PARAMS,
    label: str = "PSO + RNN",
    seed_offset: int = 200,
    verbose: bool = True,
) -> dict:
    """Run multiple independent PSO trials and summarize best, mean, std, and optimal HP."""
    runs = []
    for r in range(pso_cfg["runs"]):
        res = run_single_pso(data_bundle, mask, pso_cfg, pso_params, seed=seed_offset + r)
        runs.append(res)
        if verbose:
            print(
                f"  [{label} run {r+1}/{pso_cfg['runs']}] F1_val={res['fitness']:.4f} | "
                f"iter={res['stopped_iter']}/{pso_cfg['iters']} | hp={res['hp']}"
            )

    fits = np.array([r["fitness"] for r in runs], dtype=float)
    best_run = max(runs, key=lambda r: r["fitness"])
    summary = {
        "label": label,
        "best_fitness": float(fits.max()),
        "mean_fitness": float(fits.mean()),
        "std_fitness": float(fits.std(ddof=0)),
        "best_hp": best_run["hp"],
        "runs": runs,
    }
    if verbose:
        print(
            f"  [{label} summary] best={summary['best_fitness']:.4f} | "
            f"mean={summary['mean_fitness']:.4f} | std={summary['std_fitness']:.4f}"
        )
    return summary
