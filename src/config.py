"""Centralized configuration and metadata for Smart Room Occupancy Estimation (Kelompok X3)."""

from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "Occupancy_Estimation.csv"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

SEED = 42
TARGET = "Room_Occupancy_Count"
N_CLASSES = 4
CLASS_NAMES = [0, 1, 2, 3]

PROJECT_INFO = {
    "title": "Smart Room Occupancy Estimation & Intelligent HVAC Decision System",
    "subtitle": "Hybrid Intelligent System: GA -> PSO -> RNN -> Fuzzy Logic (Mamdani) -> Streamlit",
    "course": "TE2514031 - Kecerdasan Buatan",
    "semester": "Gasal 2026/2027",
    "class_name": "Kelas X",
    "group": "Kelompok X3",
    "institution": "Institut Teknologi Kalimantan (ITK)",
    "lecturer": "Happy Aprillia, S.ST., M.T., M.Eng., Ph.D.",
    "dataset_name": "Room Occupancy Estimation (UCI Machine Learning Repository ID 864)",
    "dataset_url": "https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation",
    "members": [
        {"nim": "10231071", "name": "Norbertino Eurakha Nandatoti"},
        {"nim": "10231023", "name": "Betran"},
        {"nim": "17231002", "name": "Adinda Exsodina Br Ginting"},
    ],
}

SENSOR_GROUPS = {
    "Temperature (°C)": ["S1_Temp", "S2_Temp", "S3_Temp", "S4_Temp"],
    "Light (Lux)": ["S1_Light", "S2_Light", "S3_Light", "S4_Light"],
    "Sound (V)": ["S1_Sound", "S2_Sound", "S3_Sound", "S4_Sound"],
    "CO2 (ppm & Slope)": ["S5_CO2", "S5_CO2_Slope"],
    "PIR Motion (0/1)": ["S6_PIR", "S7_PIR"],
}

# Baseline RNN hyperparameters (used in Model A and Model B)
DEFAULT_HP = {
    "lr": 1e-3,
    "units": 32,
    "dropout": 0.2,
    "seq_len": 5,
    "batch": 32,
}

# Genetic Algorithm parameters & experiment budgets
GA_PARAMS = {
    "crossover_rate": 0.8,
    "mutation_rate": 0.05,
    "tournament_k": 3,
    "lam": 0.015,
    "beta": 0.0,
    "min_delta": 1e-4,
}
GA_LAMBDA_TRIALS = (0.0, 0.005, GA_PARAMS["lam"], 0.03)
GA_LAMBDA_VAL_TOLERANCE = 0.002
GA_SENSOR_BETA = 0.005
# Predeclared (relevance bonus, redundancy penalty) sensitivity experiments.
GA_OBJECTIVE_TRIALS = ((0.005, 0.0), (0.005, 0.005), (0.015, 0.005))

# Particle Swarm Optimization search space & swarm constants
PSO_BATCHES = [16, 32, 64, 128]
PSO_BOUNDS = np.array([
    [-3.7, -2.3],  # log10(learning_rate): ~0.0002 to 0.005
    [16.0, 96.0],  # SimpleRNN hidden units
    [0.0, 0.45],   # Dropout rate
    [3.0, 15.0],   # Sequence length (window size)
    [0.0, 3.99],   # Index into PSO_BATCHES
], dtype=float)

PSO_SPACE_SPEC = [
    {"Parameter": "Learning Rate (log10)", "Min": "1e-3.7 (0.0002)", "Max": "1e-2.3 (0.0050)", "Type": "Continuous (log-scale)"},
    {"Parameter": "RNN Hidden Units", "Min": "16", "Max": "96", "Type": "Integer"},
    {"Parameter": "Dropout Rate", "Min": "0.00", "Max": "0.45", "Type": "Continuous"},
    {"Parameter": "Sequence Length (Window)", "Min": "3", "Max": "15", "Type": "Integer"},
    {"Parameter": "Batch Size", "Min": "16", "Max": "128", "Type": "Discrete {16, 32, 64, 128}"},
]

PSO_PARAMS = {
    "w": 0.7,
    "c1": 1.5,
    "c2": 1.5,
    "min_delta": 1e-4,
}


def get_experiment_config(fast_mode: bool = False) -> dict:
    """Return GA, PSO, and final training budgets."""
    if fast_mode:
        return {
            "fast_mode": True,
            "ga_cfg": {"pop": 6, "gens": 4, "patience": 2, "runs": 3, "epochs": 4},
            "pso_cfg": {"swarm": 6, "iters": 4, "patience": 2, "runs": 3, "epochs": 4},
            "final_epochs": 25,
            "final_seeds": [1, 2, 3],
        }
    return {
        "fast_mode": False,
        "ga_cfg": {"pop": 10, "gens": 7, "patience": 3, "runs": 3, "epochs": 6},
        "pso_cfg": {"swarm": 8, "iters": 6, "patience": 3, "runs": 3, "epochs": 6},
        "final_epochs": 45,
        "final_seeds": [1, 2, 3, 4, 5],
    }
