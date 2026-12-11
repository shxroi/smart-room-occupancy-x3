"""Genetic Algorithm (GA) for binary sensor/feature selection."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .config import (
    CLASS_NAMES,
    DEFAULT_HP,
    GA_LAMBDA_TRIALS,
    GA_LAMBDA_VAL_TOLERANCE,
    GA_PARAMS,
    GA_SENSOR_BETA,
    GA_OBJECTIVE_TRIALS,
    SENSOR_GROUPS,
    SEED,
)
from .rnn_model import train_eval_rnn
from .sensor_characteristics import characterize_sensors, fitness_components


def _sensor_profiles(data_bundle: dict) -> dict:
    train = data_bundle["tr_df"]
    class_rows = [data_bundle["y_tr"] == cls for cls in CLASS_NAMES]
    profiles = {}
    for feature in data_bundle["features"]:
        readings = train[feature].to_numpy(dtype=float)
        by_class = [np.sort(readings[rows]) for rows in class_rows]
        stats = []
        for values in by_class:
            quantiles = np.quantile(values, [0, 0.25, 0.5, 0.75, 1]).tolist()
            entry = {"n": len(values), **dict(zip(("min", "q1", "median", "q3", "max"), quantiles))}
            if feature in SENSOR_GROUPS["PIR Motion (0/1)"]:
                entry["active_rate"] = float(np.mean(values == 1))
            stats.append(entry)

        transitions = []
        for low, high in zip(by_class, by_class[1:]):
            # Ranks from each side of a tie count wins plus half the ties.
            left = np.searchsorted(low, high, side="left")
            right = np.searchsorted(low, high, side="right")
            transitions.append(float((left + right).mean() / (2 * len(low))))
        profiles[feature] = {
            "score": max(0.0, 2 * min(transitions) - 1),
            "transitions": transitions,
            "by_occupancy": stats,
        }
    return profiles


def _validation_evaluator(data_bundle: dict, base_hp: dict, epochs: int) -> Callable[[tuple[int, ...]], float]:
    cache: dict[tuple[int, ...], float] = {}

    def evaluate(mask: tuple[int, ...]) -> float:
        if mask not in cache:
            val_f1, _, _ = train_eval_rnn(data_bundle, mask, base_hp, epochs, seed=SEED)
            cache[mask] = val_f1
        return cache[mask]

    return evaluate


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
    *,
    validation_f1: Callable[[tuple[int, ...]], float] | None = None,
    sensor_scores: np.ndarray | None = None,
    redundancy: np.ndarray | None = None,
) -> dict:
    """Execute one independent GA run and return best chromosome, fitness, and convergence trace."""
    rng = np.random.default_rng(seed)
    n_features = len(data_bundle["features"])
    if validation_f1 is None:
        validation_f1 = _validation_evaluator(data_bundle, base_hp, ga_cfg["epochs"])
    beta = ga_params.get("beta", 0.0)
    if beta and sensor_scores is None:
        raise ValueError("The sensor objective requires training sensor scores.")
    if ga_params.get("gamma", 0) and redundancy is None:
        raise ValueError("The redundancy objective requires training correlations.")
    cache: dict[tuple[int, ...], float] = {}

    def evaluate_fitness(chrom: np.ndarray) -> float:
        key = tuple(int(x) for x in chrom)
        if key not in cache:
            cache[key] = fitness_components(
                chrom, validation_f1(key), ga_params, sensor_scores, redundancy,
            )["fitness"]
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
    *,
    validation_f1: Callable[[tuple[int, ...]], float] | None = None,
    sensor_scores: np.ndarray | None = None,
    redundancy: np.ndarray | None = None,
) -> dict:
    """Run multiple independent GA trials and summarize best, mean, std, and feature frequencies."""
    features = data_bundle["features"]
    if validation_f1 is None:
        validation_f1 = _validation_evaluator(data_bundle, base_hp, ga_cfg["epochs"])
    runs = []
    for r in range(ga_cfg["runs"]):
        res = run_single_ga(
            data_bundle, ga_cfg, ga_params, base_hp, seed=100 + r,
            validation_f1=validation_f1, sensor_scores=sensor_scores, redundancy=redundancy,
        )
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


def run_ga_revision(data_bundle: dict, ga_cfg: dict) -> tuple[dict, list[tuple[str, dict, dict]], dict]:
    """Compare GA objectives using one cache of fixed-seed, unpenalized validation scores."""
    profiles = _sensor_profiles(data_bundle)
    evaluate = _validation_evaluator(data_bundle, DEFAULT_HP, ga_cfg["epochs"])
    trials = []
    outcomes = {}
    for lam in GA_LAMBDA_TRIALS:
        params = {**GA_PARAMS, "lam": lam}
        print(f"  [Lambda sweep] lambda={lam:g}, beta=0", flush=True)
        result = run_ga_experiments(data_bundle, ga_cfg, params, validation_f1=evaluate)
        mask = tuple(result["best_chromosome"])
        outcomes[lam] = (params, result)
        trials.append({"lambda": lam, "val_f1": evaluate(mask), "n_features": sum(mask)})

    best_val_f1 = max(trial["val_f1"] for trial in trials)
    chosen = min(
        (trial for trial in trials if trial["val_f1"] >= best_val_f1 - GA_LAMBDA_VAL_TOLERANCE),
        key=lambda trial: (trial["n_features"], -trial["val_f1"], trial["lambda"]),
    )
    tuned_lam = chosen["lambda"]
    deployed_params = {**GA_PARAMS, "lam": tuned_lam, "beta": GA_SENSOR_BETA}
    print(f"  [Sensor objective] lambda={tuned_lam:g}, beta={GA_SENSOR_BETA:g}", flush=True)
    sensor_scores = np.array([profiles[f]["score"] for f in data_bundle["features"]])
    revised = run_ga_experiments(
        data_bundle, ga_cfg, deployed_params, validation_f1=evaluate, sensor_scores=sensor_scores,
    )
    legacy_params, legacy_result = deployed_params, revised
    characteristics = characterize_sensors(data_bundle)
    relevance = np.asarray(characteristics["scores"])
    redundancy = np.asarray(characteristics["redundancy"])
    # Predeclared sensitivity trials, selected strictly using validation F1.
    candidates = [("Tuned lambda", *outcomes[tuned_lam])]
    candidates.append(("Tuned lambda + sensor score", legacy_params, legacy_result))
    objective_trials = []
    for beta, gamma in GA_OBJECTIVE_TRIALS:
        params = {**GA_PARAMS, "lam": tuned_lam, "beta": beta, "gamma": gamma,
                  "objective": "heterogeneous"}
        name = f"Sensor relevance beta={beta:g}, gamma={gamma:g}"
        result = run_ga_experiments(data_bundle, ga_cfg, params,
            validation_f1=evaluate, sensor_scores=relevance, redundancy=redundancy)
        candidates.append((name, params, result))
    for name, params, result in candidates:
        candidate_mask = tuple(result["best_chromosome"])
        objective_trials.append({"variant": name, "val_f1": evaluate(candidate_mask),
                                 "n_features": sum(candidate_mask), "beta": params["beta"],
                                 "gamma": params.get("gamma", 0)})
    winner = max(range(len(candidates)), key=lambda i: (
        objective_trials[i]["val_f1"], -objective_trials[i]["n_features"], -i))
    deployed_name, deployed_params, revised = candidates[winner]
    mask = tuple(revised["best_chromosome"])
    base_val_f1 = evaluate(mask)
    ablation = []
    if sum(mask) > 1:
        print("  [Validation ablation] Retraining with one selected channel removed at a time", flush=True)
        for i, (feature, selected) in enumerate(zip(data_bundle["features"], mask)):
            if selected:
                without_f1 = evaluate(mask[:i] + (0,) + mask[i + 1:])
                ablation.append({
                    "feature": feature,
                    "without_f1": without_f1,
                    "delta_f1": base_val_f1 - without_f1,
                })

    variants = [
        ("Original GA", *outcomes[GA_PARAMS["lam"]]),
        *[candidate for i, candidate in enumerate(candidates) if i != winner],
        candidates[winner],  # Pipeline deploys the last entry, selected without test scores.
    ]
    revision = {
        "sensor_profile": profiles,
        "lambda_trials": trials,
        "lambda_val_tolerance": GA_LAMBDA_VAL_TOLERANCE,
        "selected_lambda": tuned_lam,
        "beta": deployed_params["beta"],
        "objective_version": 2,
        "characteristics": characteristics,
        "objective_trials": objective_trials,
        "deployed_variant": deployed_name,
        "fitness_components": fitness_components(mask, base_val_f1, deployed_params,
            relevance if deployed_params.get("objective") == "heterogeneous" else
            (sensor_scores if deployed_params["beta"] else None),
            redundancy if deployed_params.get("objective") == "heterogeneous" else None),
        "validation_ablation": ablation,
        "base_val_f1": base_val_f1,
    }
    return revised, variants, revision
