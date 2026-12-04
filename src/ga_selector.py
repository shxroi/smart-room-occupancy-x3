"""Genetic Algorithm (GA) for binary sensor/feature selection."""

from __future__ import annotations

import numpy as np

from .config import DEFAULT_HP, GA_PARAMS
from .rnn_model import train_eval_rnn


def init_population(pop_size: int, n_features: int, rng: np.random.Generator) -> np.ndarray:
    """Initialize binary chromosomes ensuring at least 1 active sensor per individual."""
    pop = rng.integers(0, 2, size=(pop_size, n_features))
    for chrom in pop:
        if chrom.sum() == 0:
            chrom[rng.integers(n_features)] = 1
    return pop


def _tournament_select(pop: np.ndarray, fits: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    ids = rng.integers(0, len(pop), size=k)
    return pop[ids[np.argmax(fits[ids])]]


def _uniform_crossover(a: np.ndarray, b: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < rate:
        return np.where(rng.random(len(a)) < 0.5, a, b)
    return a.copy()


def _bitflip_mutate(chrom: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    mutated = np.where(rng.random(len(chrom)) < rate, 1 - chrom, chrom)
    if mutated.sum() == 0:
        mutated[rng.integers(len(mutated))] = 1
    return mutated


def run_single_ga(
    data_bundle: dict,
    ga_cfg: dict,
    ga_params: dict = GA_PARAMS,
    base_hp: dict = DEFAULT_HP,
    seed: int = 100,
) -> dict:
    """Execute one independent GA run and return best chromosome, fitness, and convergence trace."""
    rng = np.random.default_rng(seed)
    n_features = len(data_bundle["features"])
    cache: dict[tuple[int, ...], float] = {}

    def evaluate_fitness(chrom: np.ndarray) -> float:
        key = tuple(int(x) for x in chrom)
        if key not in cache:
            val_f1, _, _ = train_eval_rnn(data_bundle, chrom, base_hp, ga_cfg["epochs"], seed=42)
            cache[key] = float(val_f1 - ga_params["lam"] * (sum(key) / n_features))
        return cache[key]

    pop = init_population(ga_cfg["pop"], n_features, rng)
    best_hist: list[float] = []
    mean_hist: list[float] = []
    best_chrom = None
    best_fit = -1e9
    stall = 0
    stopped_gen = 0

    for gen in range(ga_cfg["gens"]):
        fits = np.array([evaluate_fitness(c) for c in pop], dtype=float)
        stopped_gen = gen + 1
        gen_best = float(fits.max())
        best_hist.append(gen_best)
        mean_hist.append(float(fits.mean()))

        if gen_best > best_fit + ga_params["min_delta"]:
            stall = 0
        else:
            stall += 1

        if gen_best > best_fit:
            best_fit = gen_best
            best_chrom = pop[int(fits.argmax())].copy()

        if stall >= ga_cfg["patience"] or gen == ga_cfg["gens"] - 1:
            break

        # Elitism + tournament selection + uniform crossover + bit-flip mutation
        next_pop = [pop[int(fits.argmax())].copy()]
        while len(next_pop) < ga_cfg["pop"]:
            p1 = _tournament_select(pop, fits, ga_params["tournament_k"], rng)
            p2 = _tournament_select(pop, fits, ga_params["tournament_k"], rng)
            child = _uniform_crossover(p1, p2, ga_params["crossover_rate"], rng)
            child = _bitflip_mutate(child, ga_params["mutation_rate"], rng)
            next_pop.append(child)
        pop = np.array(next_pop)

    # Pad histories to equal length for multi-run aggregation
    while len(best_hist) < ga_cfg["gens"]:
        best_hist.append(best_hist[-1])
        mean_hist.append(mean_hist[-1])

    return {
        "seed": int(seed),
        "chromosome": best_chrom.tolist(),
        "n_selected": int(best_chrom.sum()),
        "fitness": float(best_fit),
        "best_hist": best_hist,
        "mean_hist": mean_hist,
        "stopped_gen": int(stopped_gen),
        "unique_evaluated": int(len(cache)),
    }


def run_ga_experiments(
    data_bundle: dict,
    ga_cfg: dict,
    ga_params: dict = GA_PARAMS,
    base_hp: dict = DEFAULT_HP,
    verbose: bool = True,
) -> dict:
    """Run multiple independent GA trials and summarize best, mean, std, and feature frequencies."""
    features = data_bundle["features"]
    runs = []
    for r in range(ga_cfg["runs"]):
        res = run_single_ga(data_bundle, ga_cfg, ga_params, base_hp, seed=100 + r)
        runs.append(res)
        if verbose:
            print(
                f"  [GA run {r+1}/{ga_cfg['runs']}] fitness={res['fitness']:.4f} | "
                f"sensors={res['n_selected']}/{len(features)} | gen={res['stopped_gen']}/{ga_cfg['gens']}"
            )

    fits = np.array([r["fitness"] for r in runs], dtype=float)
    best_run = max(runs, key=lambda r: r["fitness"])
    best_mask = np.array(best_run["chromosome"], dtype=int)
    selected_features = [f for f, m in zip(features, best_mask) if m == 1]

    freq = np.mean([r["chromosome"] for r in runs], axis=0)
    feature_frequency = {f: round(float(v), 4) for f, v in zip(features, freq)}

    summary = {
        "best_fitness": float(fits.max()),
        "mean_fitness": float(fits.mean()),
        "std_fitness": float(fits.std(ddof=0)),
        "best_chromosome": best_mask.tolist(),
        "selected_features": selected_features,
        "feature_frequency": feature_frequency,
        "runs": runs,
    }
    if verbose:
        print(
            f"  [GA summary] best={summary['best_fitness']:.4f} | "
            f"mean={summary['mean_fitness']:.4f} | std={summary['std_fitness']:.4f}"
        )
        print(f"  [GA selected ({len(selected_features)}/{len(features)})] {selected_features}")
    return summary
