# Smart Room Occupancy Estimation & Intelligent HVAC Decision System

**Hybrid Intelligent System: Genetic Algorithm (GA) → Particle Swarm Optimization (PSO) → SimpleRNN → Fuzzy Logic (Mamdani) → Streamlit**

> **Tugas Besar Kecerdasan Buatan (TE2514031)** — Kelas X · Semester Gasal 2026/2027  
> **Institut Teknologi Kalimantan (ITK)**  
> **Pengampu:** Happy Aprillia, S.ST., M.T., M.Eng., Ph.D.

---

## Team Members (Kelompok X3)

| NIM | Name |
|---|---|
| `10231071` | Norbertino Eurakha Nandatoti |
| `10231023` | Betran |
| `17231002` | Adinda Exsodina Br Ginting |

---

## Problem Statement & Architecture

Static HVAC control either wastes energy cooling empty rooms or compromises air quality in occupied spaces, while camera-based occupancy counting raises privacy concerns. This project estimates room occupancy (**0–3 occupants**) strictly from **16 non-intrusive environmental sensors** (Temperature, Light, Sound, CO₂, CO₂ Slope, and PIR motion) from the [UCI Room Occupancy Estimation Dataset (ID 864)](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation) and maps the estimate plus live CO₂ concentration into an explainable HVAC control level (**Minimum, Low, Medium, High**).

```text
UCI Dataset (ID 864)
   │
   ▼
Preprocessing (Chronological Sort → Gap-Aware Blocked Split → Train-Only StandardScaler → Class Weights)
   │
   ▼
Genetic Algorithm (Binary Chromosome Sensor Selection)
   │
   ▼
Particle Swarm Optimization (5D SimpleRNN Hyperparameter Tuning: lr, units, dropout, seq_len, batch)
   │
   ▼
SimpleRNN Prediction Engine (Softmax p(0..3) → Expected Occupancy = Σ p(k)·k)
   │
   ▼
Mamdani Fuzzy Inference System (Expected Occupancy + CO₂ ppm → Centroid Defuzzification → HVAC Level)
   │
   ▼
Interactive 8-Page Streamlit Dashboard
```

---

## Repository Structure

```text
smart-room-occupancy-x3/
├── .streamlit/
│   └── config.toml                 # Streamlit theme & server configuration
├── artifacts/                      # Pre-trained model, scalers, metrics, sample CSVs
│   ├── model_final.keras           # Best Model D (GA + PSO + SimpleRNN)
│   ├── model_weights.npz           # Portable NumPy weight backup
│   ├── scaler.joblib               # Train-fitted StandardScaler
│   ├── scaler_params.json          # Pure-JSON scaler backup
│   ├── results.json                # Complete GA, PSO, RNN, Fuzzy & Model A–E results
│   ├── data_clean.csv              # Clean chronologically sorted dataset
│   ├── sample_input.csv            # Ready-to-upload CSV for batch simulation
│   └── test_predictions.csv        # Test-set predictions & HVAC decisions
├── data/
│   └── Occupancy_Estimation.csv    # Original UCI ID 864 dataset
├── notebooks/
│   └── X3_Smart_Room_Occupancy_Hybrid_AI.ipynb  # Clean, bug-fixed end-to-end notebook
├── src/
│   ├── config.py                   # Centralized settings, team info, search spaces
│   ├── preprocessing.py            # Gap-aware blocked chronological split & scaling
│   ├── ga_selector.py              # Genetic Algorithm for sensor selection
│   ├── pso_optimizer.py            # Particle Swarm Optimization for RNN hyperparameters
│   ├── rnn_model.py                # SimpleRNN architecture, training & evaluation metrics
│   ├── fuzzy_hvac.py               # Mamdani Fuzzy Logic system for HVAC recommendations
│   └── hybrid_pipeline.py          # Unified inference & comparative experiment runner (A–E)
├── app.py                          # 8-page Streamlit web dashboard
├── train_pipeline.py               # Reproducible CLI script to train & regenerate artifacts
├── requirements.txt                # Dependencies for local & Streamlit Community Cloud
└── README.md
```

---

## Experimental Summary (Models A–E)

### Comparative Experiments (5 Independent Seeds, Blocked Chronological Split `N_BLOCKS = 36`)

| Model | Sensors | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | MAE (Expected Occ) |
|---|---:|---:|---:|---:|---:|---:|
| **A: Baseline RNN** | 16 | `0.9829 ± 0.0022` | `0.9545 ± 0.0065` | `0.9343 ± 0.0081` | `0.9392 ± 0.0077` | `0.0273 ± 0.0092` |
| **B: GA + RNN** | 10 | `0.9849 ± 0.0003` | `0.9563 ± 0.0022` | `0.9414 ± 0.0009` | `0.9439 ± 0.0010` | `0.0167 ± 0.0006` |
| **C: PSO + RNN** | 16 | `0.9810 ± 0.0009` | `0.9440 ± 0.0059` | `0.9291 ± 0.0031` | `0.9310 ± 0.0034` | `0.0213 ± 0.0008` |
| **D: GA + PSO + RNN** | 10 | `0.9824 ± 0.0018` | `0.9520 ± 0.0041` | `0.9337 ± 0.0068` | `0.9357 ± 0.0065` | `0.0189 ± 0.0024` |
| *Dummy (Always 0)* | 0 | `0.8051` | `0.2013` | `0.2500` | `0.2230` | `0.4090` |

### Optimization & Model E (Fuzzy HVAC) Highlights

- **GA Sensor Selection (3 independent runs):** Best fitness `0.9821` | Mean `0.9780 ± 0.0031` — selected **10/16 sensors** (**37.5% reduction**) covering all five modalities: `S3_Temp, S4_Temp, S1_Light, S2_Light, S3_Light, S4_Light, S2_Sound, S3_Sound, S5_CO2, S7_PIR`.
- **PSO Hyperparameter Optimization (3 independent runs on GA sensors):** Best val Macro-F1 `0.9975` | Mean `0.9960 ± 0.0011` — optimal HP: `lr=0.00118`, `units=48`, `dropout=0.125`, `seq_len=7`, `batch=16`.
- **Model E (GA + PSO + RNN + Fuzzy Mamdani HVAC):**
  - HVAC Label Agreement vs. Ground-Truth Reference: **`98.50%`**
  - Within ±1 HVAC Level: **`100.00%`**
  - HVAC Score MAE: **`0.27 / 100`** (`under-provision: 0.08%`, `over-provision: 1.43%`)
  - Monotonic HVAC Escalation (Occupancy `0 → 1 → 2 → 3`): **`True`** (`13.32 → 36.46 → 73.45 → 75.83`)

---

## Running Locally

```bash
# 1. Create and activate a virtual environment (Python 3.11 recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit dashboard (uses pre-computed artifacts/)
streamlit run app.py

# (Optional) Re-run the entire training & optimization pipeline
python train_pipeline.py
# Or fast verification mode:
python train_pipeline.py --fast
```

---

## Deploying to GitHub & Streamlit Community Cloud

1. **Create a public GitHub repository** (e.g., `smart-room-occupancy-x3`) and push this folder:
   ```bash
   git add .
   git commit -m "Initial commit: Hybrid GA-PSO-RNN-Fuzzy Smart Room Occupancy System (X3)"
   git remote add origin https://github.com/<your-username>/smart-room-occupancy-x3.git
   git push -u origin main
   ```
2. **Deploy on Streamlit Community Cloud** ([share.streamlit.io](https://share.streamlit.io)):
   - Click **Create app** → **Deploy a public app from GitHub**
   - Select your repository (`<your-username>/smart-room-occupancy-x3`), branch `main`, and main file path `app.py`
   - Under **Advanced settings**, select **Python 3.11**
   - Click **Deploy!** (Ensure visibility is **Public** so it opens without login/permission prompts.)

---

## Links

- **GitHub Repository:** `https://github.com/shxroi/smart-room-occupancy-x3`
- **Live Streamlit Dashboard:** `https://smart-room-occupancy-x3.streamlit.app/`
- **Demo Video:** `https://drive.google.com/drive/folders/1cSz1EcNzNB4jY8vLiXY66X8UovK7QICy?usp=sharing`
