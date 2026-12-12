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

Static HVAC control can waste energy in empty rooms or compromise air quality in occupied spaces. This project estimates **0–3 occupants** from **16 channels across seven non-intrusive sensor nodes** in the [UCI Room Occupancy Estimation Dataset (ID 864)](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation). The channels record temperature, light, sound, CO₂, a derived CO₂ slope, and PIR motion. Fuzzy inference maps the occupancy estimate and CO₂ concentration to an HVAC recommendation (**Minimum, Low, Medium, High**).

```text
UCI Dataset (ID 864)
   │
   ▼
Preprocessing (Chronological Sort → Gap-Aware Blocked Split → Train-Only StandardScaler → Class Weights)
   │
   ▼
Genetic Algorithm (Train-Only Sensor Profiles → λ Sweep → Binary Channel Selection)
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
│   └── X3_Smart_Room_Occupancy_Hybrid_AI.ipynb  # Read or regenerate the canonical experiment artifacts
├── src/
│   ├── config.py                   # Centralized settings, team info, search spaces
│   ├── preprocessing.py            # Gap-aware blocked chronological split & scaling
│   ├── ga_selector.py              # Sensor profiles, λ sweep, and genetic feature selection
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

### GA fitness and sensor consistency

`fitness = validation Macro-F1 − λ × selected_channels / total_channels + β × consistency`

For each channel and each adjacent occupancy pair (`0→1`, `1→2`, `2→3`), estimate the probability that a randomly drawn reading from the higher class is greater. Ties count half. The channel score is `max(0, 2 × minimum_pair_probability − 1)`. The chromosome score averages the selected channels, including zero scores. All three probabilities and the chart distributions come from training data only. This rewards consistent increases without requiring every sensor or model prediction to increase.

GA first tries `λ ∈ {0, 0.005, 0.015, 0.03}` with `β = 0`. Among the winning masks within `0.002` of the highest validation Macro-F1, it chooses the smallest subset, then higher validation Macro-F1, then smaller λ. The comparison holds the RNN hyperparameters, seeds, and test timestamps fixed for **Original GA** (`λ = 0.015`, `β = 0`), **Tuned lambda**, and **Tuned lambda + sensor score** (`β = 0.005`). Model D runs PSO on the revised GA subset.

The validation drop-one table measures the Macro-F1 difference when a selected channel is removed. It answers a different question from the training consistency rank. The prediction trend reports a validation association, not a causal or monotonicity guarantee.

### Revised sensor-characteristic experiments

The chromosome remains binary: a gene controls whether a channel is included, not
its measured value or power state. The RNN still receives standardized measurements.
The revised training pipeline compares the existing objectives with:

`fitness = validation Macro-F1 − λ × k/d + β × mean relevance − γ × mean redundancy`

- Relevance is training-only `I(channel; occupancy) / H(occupancy)`, clipped to
  `[0, 1]`. PIR uses discrete mutual information; other measured channels use the
  continuous estimator. Light is treated as measured intensity despite its integer
  recording resolution. Decreasing and non-monotonic associations can contribute.
- Redundancy is mean absolute Spearman correlation over unique selected pairs
  (zero for a single channel). This catches rank-related overlap, not every form
  of nonlinear dependence. Neither score measures causality or hardware power cost.
- Predeclared `(β, γ)` trials are `(0.005, 0)`, `(0.005, 0.005)`, `(0.015, 0.005)`.
  After the λ sweep, candidates include tuned GA, the previous increasing-sensor
  bonus, and all three new objectives. The highest unpenalized validation F1 wins;
  ties favor fewer channels, then earlier candidates. Test results never choose
  the winner. A new objective is not automatically preferred over the baseline.
- Twelve experiments train each characteristic alone and remove each from the
  full input: temperature, light, sound, CO₂ concentration, CO₂ slope, and PIR.
  They share baseline RNN hyperparameters, seeds, and test endpoints with Model A.
  These experiments measure predictive utility rather than simulated physical
  sensor failure. They do not guarantee transfer to another room.

Per-class distributions and drop-one-channel analysis remain available. Associations
use only training data, while validation selects objectives. The existing blocked
split is retained; this is not a separately collected future deployment test.

**Use full training for the final report:** five seeds, up to 45 final epochs,
GA population 10 / seven generations, and PSO swarm eight / six iterations.
Early stopping may finish before those maxima. `--fast` is for diagnostics.

```powershell
# Full training; generates revised experiments and updates dashboard artifacts
.\.venv\Scripts\python.exe train_pipeline.py

# Alternatively, preserve bundled artifacts while evaluating a separate run
.\.venv\Scripts\python.exe train_pipeline.py --artifacts-dir artifacts_full
```

The dashboard reads `artifacts/`; a separate output folder is not loaded automatically.
Results record the complete experiment budget. The modality experiments add 60
final fits in full mode, so retraining can take substantially longer.

The simulation now has **3D / 2D** views. Drag the 3D room to rotate, scroll to zoom,
and hover over nodes for readings. Person markers illustrate the predicted count;
their positions and node heights are schematic. HVAC is a recommendation, not a
physical cooling simulation. The camera orientation persists when inputs change.

Methods: [scikit-learn mutual information](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_classif.html),
[UCI sensor descriptions](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation).

### Bundled results from the previous revision (`--fast`, three seeds)

The following tables describe the committed model, not a completed run of the new
sensor-characteristic experiments. The dashboard labels the loaded training mode.

All classification scores below use the same 1,185 eligible test timestamps from the 36-block split. Values are mean ± population standard deviation across seeds 1, 2, and 3.

| GA variant | λ | β | Channels | Test Macro-F1 |
|---|---:|---:|---:|---:|
| Original GA | 0.015 | 0 | 8 | 0.9347 ± 0.0053 |
| Tuned lambda | 0 | 0 | 8 | 0.9347 ± 0.0053 |
| Tuned lambda + sensor score | 0 | 0.005 | 8 | 0.9347 ± 0.0053 |

The four λ trials tied on validation Macro-F1 (`0.9866`) and channel count (eight), so the tie-break selected `λ = 0`. All three comparison variants selected the same channels. Adding the sensor score did not change test Macro-F1 in this run. The experiment does not establish a gain or rule out changes with a larger search budget.

### Models A–E

| Model | Channels | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | MAE (Expected Occ) |
|---|---:|---:|---:|---:|---:|---:|
| **A: Baseline RNN** | 16 | `0.9809 ± 0.0017` | `0.9429 ± 0.0060` | `0.9322 ± 0.0063` | `0.9304 ± 0.0064` | `0.0288 ± 0.0112` |
| **B: GA + RNN** | 8 | `0.9817 ± 0.0016` | `0.9473 ± 0.0037` | `0.9373 ± 0.0049` | `0.9347 ± 0.0053` | `0.0206 ± 0.0025` |
| **C: PSO + RNN** | 16 | `0.9767 ± 0.0045` | `0.9267 ± 0.0138` | `0.9172 ± 0.0159` | `0.9151 ± 0.0168` | `0.0278 ± 0.0058` |
| **D: GA + PSO + RNN** | 8 | `0.9826 ± 0.0020` | `0.9486 ± 0.0056` | `0.9382 ± 0.0074` | `0.9366 ± 0.0075` | `0.0189 ± 0.0030` |
| *Dummy (Always 0)* | 0 | `0.8051` | `0.2013` | `0.2500` | `0.2230` | `0.4025` |

On the training split, `S5_CO2` had the highest consistency score (`0.4521`). It was not selected for the RNN in this run and still feeds Fuzzy HVAC. The largest validation drop among selected channels came from removing `S2_Light` (`−0.1731` Macro-F1 in the GA-stage fit).

### Optimization and HVAC

- **GA sensor selection (three runs):** Best fitness `0.9867`, mean `0.9819 ± 0.0040`. The final mask uses eight of 16 channels: `S2_Temp`, `S1_Light`, `S2_Light`, `S3_Light`, `S4_Light`, `S1_Sound`, `S3_Sound`, `S7_PIR`.
- **PSO on the revised GA channels (three runs):** Best validation Macro-F1 `0.9945`, mean `0.9910 ± 0.0025`. Hyperparameters: `lr=0.000399`, `units=88`, `dropout=0.0521`, `seq_len=11`, `batch=16`.
- **Model E:** The HVAC level agreed with the fuzzy reference computed from recorded occupancy and CO₂ on `98.4%` of test windows. All predictions were within one level. HVAC score MAE was `0.27 / 100`. The mean HVAC score increased across the four recorded occupancy classes.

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

In **Prediction / Simulation → Manual Sensor Input**, choose a room preset, adjust the sensor controls, and select a channel to inspect. The [lab schematic](https://spcrc.iiit.ac.in/blog/posts/8_dataset_occupancy.html#sensor-node-placement) shows the seven nodes and current readings, not occupant locations. The adjacent chart shows the selected channel by recorded occupancy on the training split. For PIR, it shows the fraction of readings with detected motion. The chart stacks below the schematic on narrow screens. **GA Optimization** shows the fitness components, λ trials, and validation ablation. **Model Comparison (A–E)** shows the three-variant Macro-F1 chart below the results table.

### Matched sensor-characteristic comparison

Open **Model Comparison (A–E) → Perbandingan Revisi Karakteristik Sensor — Sebelum vs Sesudah**. This section reads `artifacts/sensor_comparison.json`, independently of the deployed model and its historical A–E metrics.

The comparison retrains the previous directional-score GA and the revised mutual-information objectives under the same GA budget per objective. The revision searches three predeclared weight configurations versus one legacy configuration, so its total search budget is larger. The revised candidate is selected by validation Macro-F1, then fewer channels, then predeclared trial order. Test scores never select the candidate. The final comparison uses:

- Five paired seeds (`1–5`), up to 45 final epochs with the existing early-stopping rules.
- The same fixed baseline RNN (`32` units, window `5`, dropout `0.2`, learning rate `0.001`, batch `32`); PSO is not retuned in this experiment.
- Three GA runs per objective, population `10`, up to `7` generations, and `6` evaluation epochs. The sparsity coefficient is held at the previous deployment's value to isolate the change in sensor scoring.
- Identical blocked test endpoints, including the history requirement of the deployed comparison. The packaged deployment gives `1,185` common endpoints.
- A control using all channels, and `Only` / `Without` experiments for temperature, light, sound, CO2 level, CO2 slope, and PIR.

The dashboard shows mean ± population standard deviation, paired before/after deltas, selected channels and their MI estimates, modality experiments, and per-seed metrics. Positive delta means higher test Macro-F1, not proof of statistical significance or a causal sensor effect. Identical selected masks reuse the same deterministic per-seed evaluation. No experiment replaces `model_final.keras` or `results.json` automatically.

Packaged full-budget results ([raw experiment](artifacts/sensor_comparison.json)):

| Condition | Channels | Test Macro-F1 (mean ± std) | Accuracy (mean) | MAE expected (people) |
| --- | ---: | ---: | ---: | ---: |
| All-channel control | 16 | 0.934356 ± 0.006992 | 98.1941% | 0.024895 |
| Before: legacy directional score | 10 | 0.935098 ± 0.001163 | 98.2110% | 0.019405 |
| After: sensor characteristics | 10 | 0.935098 ± 0.001163 | 98.2110% | 0.019405 |

All three revised weight configurations selected the same mask as the legacy objective. Validation scores and channel counts tied, so the first predeclared revised configuration won (`lambda=0`, `beta=0.005`, `gamma=0`); the selected configuration therefore has no active redundancy penalty. Before/after test delta is exactly **0 percentage points**. The changed fitness values reflect different objective formulas and are not evidence of improved prediction. The report contains 75 condition/seed records, backed by 70 distinct final fits because the identical before/after masks reuse evaluations.

Sensor-type experiments still reveal different predictive contributions in this setup: removing all light channels reduces mean F1 from `0.934356` to `0.835150` (−9.9206 pp); using light alone gives `0.784377`, temperature alone `0.649160`, and PIR alone `0.686699`. These results describe this dataset and training protocol, not universal sensor quality. For a presentation: *“Revisi membedakan cara menilai karakteristik sensor. Pada eksperimen ini pilihan kanal dan akurasi belum berubah, tetapi pengujian per jenis sensor menunjukkan bahwa informasi yang disumbangkan tiap jenis sensor berbeda.”*

```bash
# Full matched comparison; independent, resumable output
python train_sensor_comparison.py

# Reduced-budget diagnostic, explicitly saved outside the packaged results
python train_sensor_comparison.py --fast --output tmp/sensor_comparison_fast.json
```

The runner writes the final JSON atomically only after all conditions finish. It stores resumable validation and final-fit checkpoints under `tmp/sensor_comparison_cache`, keyed by dataset, code hashes, library versions, and protocol. Results include per-seed confusion counts so the dashboard can verify accuracy, Macro-F1, aggregates, and paired deltas. A changed deployment or source dataset is flagged when viewing an older report. Blocked evaluation is not a strictly forward-only forecasting test, and the deployed main dashboard can still show its earlier fast-training results.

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
