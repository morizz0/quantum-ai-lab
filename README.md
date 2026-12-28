# Barren Plateaus, Identity-Block Initialization, and Noise

**A five-experiment study of trainability in variational quantum classifiers**

This repository contains five self-contained experiments (plus six controls, 3b, 3c, 3d, 3e, 3f and 4b) that trace a single question from start to finish: *when does a variational quantum classifier stop learning, and what actually fixes it?* Using a small two-moons benchmark (plus three other small datasets in Experiment 3f) and CPU simulation, we first reproduce the barren plateau on a shallow hardware-efficient ansatz (Experiment 1), then remove a hidden loss floor caused by an unscaled readout and test Identity-Block Initialization (Experiment 2), switch from exact expectation values to finite measurement shots, where the identity-block model shows a clear advantage (Experiment 3; the control in Experiment 3b shows that most of it comes from the circuit, not the initialization, Experiment 3c looks at which circuit feature is responsible, Experiment 3d tests other sizes and depths, Experiment 3e tests whether a better start is the reason, and Experiment 3f repeats the comparison on three other datasets), and finally add physical depolarizing gate noise with a density-matrix simulator (Experiment 4), where both models degrade and identity blocks show no benefit with exact readout. A follow-up (Experiment 4b) separates initialization from circuit structure. Experiment 5 trains with few shots under gate noise at 6 qubits, where the circuit matters far more than the starting point. Every number, figure and log in this README comes from the scripts in this repository and is reproduced by them, except for one check of the initial circuits that is marked in Experiment 4.

**Keywords:** variational quantum classifier, barren plateau, identity-block initialization, finite-shot noise, depolarizing gate noise, density-matrix simulation, parameter-shift rule, PennyLane, PyTorch.

---

## Key results at a glance

| # | Question | Headline result |
|---|---|---|
| **1** | How fast do gradients vanish as qubits grow? | Initial gradient variance Var(g) falls **522× (≈520×)** from 4 to 12 qubits (8.41e-04 → 1.61e-06, about 2× the 2^-(n+1) 2-design prediction). The unscaled ⟨Z₀⟩ readout also caps `BCEWithLogitsLoss` at a minimum of ln(1 + e⁻¹) = **0.313**; all VQC runs level off at 0.436–0.499 test loss (87.5–88.5% accuracy), while a classical MLP reaches 0.043 (97.9%). |
| **2** | Is the bad training caused by the plateau or the readout? Does Identity-Block Initialization help? | A trainable scaled readout `logit = a⟨Z₀⟩ + b` removes the floor: at 12 qubits test loss drops to **0.079–0.096** and accuracy rises to **97.2–97.6%**. Identity blocks stop the exponential gradient decay at initialization (Var(g) drops 4.7× vs. 384× for standard init; **152×** larger at 12 qubits), but with exact simulation and Adam they give **no final improvement** over standard init (slightly worse at 4 qubits). |
| **3** | When do identity blocks pay off? | Under **16 finite shots** per circuit, Identity-Block Initialization keeps **86.7%** test accuracy when predictions are read out with 16 shots, while standard initialization collapses to **66.4%** (test loss 0.282 vs. 0.542). Exact readout hides this failure (87.5% vs. 92.0%). The initial gradient signal-to-noise ratio is ~6× higher for identity blocks at every shot count. Experiment 3b shows where this gap comes from. |
| **3b** | Is that advantage the initialization or the circuit? | **Mostly the circuit.** With 16 shots and 20 seeds, the identity-block model leads the standard one by **20.7 points**. The same mirrored circuit with a random start already gains **17.0** of them; the identity start adds **3.8**, mainly faster learning and fewer stuck runs. At 128 shots the identity start is slightly worse than a random one. |
| **3c** | Why does the mirrored circuit train better? | **It needs both few CNOT rings and a mirrored layout.** At 40 CNOTs, mirroring gains **14.0 points**; at 60 CNOTs it gains nothing. Successful runs concentrate the signal on few qubits, and the mirrored circuit often starts slightly ahead there. Experiment 3e shows that this head start is not the main reason for its lead. |
| **3d** | Does that hold at other sizes and depths? | **It grows with the number of qubits and has a depth limit.** With 16 shots the mirrored circuit leads a matched circuit by 0 points at 6 qubits, **9.3** at 10 and **20.9** at 12, where the standard circuit is close to guessing (54.6% vs. 81.5%). At 8 layers the advantage is gone and all circuits stay near 65%. |
| **3e** | Is it because of a better start? | **Mostly not.** A less scrambled start does help both circuits (by **7–12 points** at 10 qubits), but from equally scrambled starts the mirrored circuit still leads by **9.2 points** at 10 qubits and **20.9** at 12. It gets out of the scrambled state by itself; the matched circuit usually does not. |
| **3f** | Does it hold on other data? | **Yes, on all three new datasets.** At 10 qubits with 16 shots the mirrored circuit leads the matched one by **16.8 points** on circles, **23.3** on breast cancer and **13.7** on handwritten digits. With exact training the two are level. About 4 in 10 mirrored runs still fail there, and a standard classical model (RBF SVM) does better than these 16-shot circuits on every dataset. |
| **4** | How does physical gate noise affect both models? | **Gate noise hurts both models, and identity blocks show no benefit with exact readout.** On a 6-qubit density-matrix simulator, raising depolarizing gate noise p from 0 to 0.02 cuts Init Var(g) by **21×** (standard) and **12.7×** (identity). Final accuracy falls from 97.2% to **92.4%** (standard) and 96.9% to **90.3%** (identity). This run has no shot limit, so it does not test whether the Experiment 3 advantage survives gate noise. |
| **4b** | Is it the initialization or the circuit? | **Mostly the circuit.** With 2% CNOT noise and 16-shot readout, the identity start beats the 6-layer standard circuit by **6.4 points**, but the same circuit with a random start already gains **4.5** of them (it has a third fewer CNOTs). The identity start itself adds about 1–2 points, at slightly higher loss. At 0.3% CNOT noise there is no clear difference to the standard circuit (10 seeds). |
| **5** | Does the start matter when training with few shots on noisy gates? | **Only a little, at 6 qubits.** With 16 shots and 2% CNOT noise, the mirrored circuit beats the 6-layer standard circuit by **7.8 points** with random starts; the identity start adds **1.4**. With 128 shots, near-identity starts are 0.5–2.1 points *worse* than random ones. The large Experiment 3 advantage (10 qubits) does not appear at 6 qubits even without gate noise; Experiments 3b–3d examine it at 6–12 qubits (20 seeds, equal shot budget). |

---

## Repository layout

```
.
├── CLAUDE.md                             # research log, hardware rules, future roadmap
├── README.md                             # this file
├── requirements.txt                      # pinned Python dependencies
├── .gitignore
├── experiment_01_barren_plateau.py       # VQC vs. MLP, gradient scaling, unscaled readout
├── experiment_02_identity_blocks.py      # scaled readout + identity-block init (exact simulation)
├── experiment_03_shot_noise.py           # finite-shot parameter-shift training with fast binomial sampling
├── experiment_03b_circuit_controls.py    # Exp 3 with the missing control: start vs. circuit
├── experiment_03c_circuit_ablation.py    # which circuit feature helps few-shot training
├── experiment_03d_size_depth.py          # the same comparison at 6-12 qubits and 4-8 layers
├── experiment_03e_start_scrambling.py    # does a less scrambled start cause the advantage?
├── experiment_03f_other_datasets.py      # the same comparison on circles, breast cancer and digits
├── experiment_04_hardware_noise.py       # depolarizing gate noise on default.mixed (density matrix)
├── experiment_04b_circuit_controls.py    # initialization vs. circuit structure under gate noise
├── experiment_05_noisy_shot_training.py  # finite-shot training under gate noise, five arms
└── results/
    ├── exp01_summary.png                 # Exp 1 figure
    ├── exp01_metrics.json                # Exp 1 full metrics
    ├── exp01_epoch_log.csv               # Exp 1 per-epoch logs
    ├── exp01_init_gradients.csv          # Exp 1 initial gradient statistics
    ├── exp02_identity_blocks.png         # Exp 2 figure
    ├── exp02_metrics.json                # Exp 2 full metrics
    ├── exp02_epoch_log.csv               # Exp 2 per-epoch logs
    ├── exp02_init_gradients.csv          # Exp 2 initial gradient statistics
    ├── exp03_shot_noise.png              # Exp 3 figure
    ├── exp03_metrics.json                # Exp 3 full metrics
    ├── exp03_epoch_log.csv               # Exp 3 per-epoch logs
    ├── exp03_init_gradients.csv          # Exp 3 initial signal/noise/SNR
    ├── exp03b_summary.png                # Exp 3b figure
    ├── exp03b_metrics.json               # Exp 3b full metrics for all 160 runs
    ├── exp03b_epoch_log.csv              # Exp 3b per-epoch logs
    ├── exp03b_init_gradients.csv         # Exp 3b initial signal and SNR
    ├── exp03c_summary.png                # Exp 3c figure
    ├── exp03c_metrics.json               # Exp 3c full metrics, final weights and head-start test
    ├── exp03c_epoch_log.csv              # Exp 3c per-epoch logs
    ├── exp03c_init_gradients.csv         # Exp 3c initial signal and SNR
    ├── exp03d_summary.png                # Exp 3d figure
    ├── exp03d_metrics.json               # Exp 3d full metrics for all 540 runs
    ├── exp03d_epoch_log.csv              # Exp 3d per-epoch logs
    ├── exp03d_init_gradients.csv         # Exp 3d initial signal, SNR and local share
    ├── exp03e_summary.png                # Exp 3e figure
    ├── exp03e_metrics.json               # Exp 3e full metrics for all 248 runs
    ├── exp03e_epoch_log.csv              # Exp 3e per-epoch logs
    ├── exp03e_starts.csv                 # Exp 3e starts: local share, angle change, SNR
    ├── exp03f_summary.png                # Exp 3f figure
    ├── exp03f_metrics.json               # Exp 3f full metrics for all 1,080 runs
    ├── exp03f_epoch_log.csv              # Exp 3f per-epoch logs
    ├── exp03f_init_gradients.csv         # Exp 3f initial signal, SNR and local share
    ├── exp04_hardware_noise.png          # Exp 4 figure
    ├── exp04_metrics.json                # Exp 4 full metrics
    ├── exp04_epoch_log.csv               # Exp 4 per-epoch logs
    ├── exp04_init_gradients.csv          # Exp 4 initial gradient statistics
    ├── exp04b_summary.png                # Exp 4b figure
    ├── exp04b_metrics.json               # Exp 4b full metrics, final weights, test outputs
    ├── exp04b_epoch_log.csv              # Exp 4b per-epoch logs
    ├── exp04b_init_gradients.csv         # Exp 4b initial gradient statistics
    ├── exp05_summary.png                 # Exp 5 figure
    ├── exp05_metrics.json                # Exp 5 full metrics for all 1,200 runs
    ├── exp05_epoch_log.csv               # Exp 5 per-epoch logs
    └── exp05_init_gradients.csv          # Exp 5 initial gradient variance and SNR
```

All scripts are standalone: each fixes its seeds, rebuilds the same `make_moons` split (240 samples, noise 0.15, 144 train / 96 test, split seed 42; Experiment 3f adds three datasets of the same size), creates `results/` if needed, trains on CPU with PyTorch, writes its four outputs to `results/`, and prints a summary table. The `results/` directory is tracked so figures and metrics can be inspected without rerunning the experiments.

---

## Environment and reproduction

### Environment

Tested on macOS (Apple Silicon M4, 16 GB RAM, 10 CPU cores; CPU-only, no GPU) with Python 3.9.6 (arm64). Versions are pinned in `requirements.txt`:

| Package | Version | Role |
|---|---|---|
| `PennyLane` | 0.38.0 | quantum circuits, `default.qubit` and `default.mixed` (density matrix), backprop and parameter-shift |
| `autoray` | 0.7.2 | compatibility dependency (PennyLane 0.38.0 imports `autoray.autoray.NumpyMimic`, removed in autoray 0.8) |
| `torch` | 2.8.0 | tensors, autograd, Adam |
| `numpy` | 1.26.4 | numerics |
| `scipy` | 1.13.1 | numerics |
| `scikit-learn` | 1.6.1 | `make_moons`, train/test split, `StandardScaler` |
| `matplotlib` | 3.9.4 | figures (`Agg` backend, 150 dpi PNG) |

Do not upgrade `autoray` without also upgrading PennyLane.

### Exact reproduction commands

From a fresh clone:

```bash
git clone https://github.com/morizz0/quantum-ai-lab.git
cd quantum-ai-lab

python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# Run each experiment (about 1.5, 4.5, 5.3, 15, 12, 53, 40, 19, 24, 0.5 and 12 minutes respectively on the machine above)
python experiment_01_barren_plateau.py
python experiment_02_identity_blocks.py
python experiment_03_shot_noise.py
python experiment_03b_circuit_controls.py
python experiment_03c_circuit_ablation.py
python experiment_03d_size_depth.py
python experiment_03e_start_scrambling.py
python experiment_03f_other_datasets.py
python experiment_04_hardware_noise.py
python experiment_04b_circuit_controls.py
python experiment_05_noisy_shot_training.py
```

If you already have the repository folder, skip the `git clone` line. Without activating the virtual environment, run the scripts directly with `.venv/bin/python experiment_NN_<topic>.py`.

| Script | Outputs in `results/` | Runtime (M4, 10 cores) |
|---|---|---|
| `experiment_01_barren_plateau.py` | `exp01_summary.png`, `exp01_metrics.json`, `exp01_epoch_log.csv`, `exp01_init_gradients.csv` | ~87 s |
| `experiment_02_identity_blocks.py` | `exp02_identity_blocks.png`, `exp02_metrics.json`, `exp02_epoch_log.csv`, `exp02_init_gradients.csv` | ~271 s |
| `experiment_03_shot_noise.py` | `exp03_shot_noise.png`, `exp03_metrics.json`, `exp03_epoch_log.csv`, `exp03_init_gradients.csv` | ~316 s |
| `experiment_03b_circuit_controls.py` | `exp03b_summary.png`, `exp03b_metrics.json`, `exp03b_epoch_log.csv`, `exp03b_init_gradients.csv` | ~915 s (15 min) |
| `experiment_03c_circuit_ablation.py` | `exp03c_summary.png`, `exp03c_metrics.json`, `exp03c_epoch_log.csv`, `exp03c_init_gradients.csv` | ~700 s (12 min) |
| `experiment_03d_size_depth.py` | `exp03d_summary.png`, `exp03d_metrics.json`, `exp03d_epoch_log.csv`, `exp03d_init_gradients.csv` | ~3200 s (53 min) |
| `experiment_03e_start_scrambling.py` | `exp03e_summary.png`, `exp03e_metrics.json`, `exp03e_epoch_log.csv`, `exp03e_starts.csv` | ~2400 s (40 min) |
| `experiment_03f_other_datasets.py` | `exp03f_summary.png`, `exp03f_metrics.json`, `exp03f_epoch_log.csv`, `exp03f_init_gradients.csv` | ~1130 s (19 min) |
| `experiment_04_hardware_noise.py` | `exp04_hardware_noise.png`, `exp04_metrics.json`, `exp04_epoch_log.csv`, `exp04_init_gradients.csv` | ~1440 s (24 min) |
| `experiment_04b_circuit_controls.py` | `exp04b_summary.png`, `exp04b_metrics.json`, `exp04b_epoch_log.csv`, `exp04b_init_gradients.csv` | ~20 s |
| `experiment_05_noisy_shot_training.py` | `exp05_summary.png`, `exp05_metrics.json`, `exp05_epoch_log.csv`, `exp05_init_gradients.csv` | ~700 s (12 min) |

Rerunning overwrites the existing files with the same values (fixed seeds; Experiment 2 was verified against a serial rerun of a parallel job, matching bit-for-bit). Wall times vary slightly with CPU load. For Experiment 4, `python experiment_04_hardware_noise.py --timing-check` validates the noisy circuit setup and times one epoch at p = 0 and p = 0.02 without writing results. The 24-minute sweep is much slower than the other experiments: each epoch at p > 0 takes about 9 s of training, so a noisy run takes ~210 s single-process and 613–705 s when 10 worker processes share the M4's fast and efficiency cores. Noiseless runs take ~100 s single-process and 123–341 s in the sweep. Total sweep wall time was 1439 s (~24 min); seeds are fixed, so only wall time depends on scheduling.

---

## Experiment 1 — Barren plateaus and an unscaled readout

**Script:** `experiment_01_barren_plateau.py` · **Metrics:** `results/exp01_metrics.json`

### Setup

- **Data:** `sklearn.datasets.make_moons(n_samples=240, noise=0.15)`, 60/40 stratified split (144 train / 96 test), features standardized on the training set, input features tiled across the qubit register.
- **VQC:** `AngleEmbedding(rotation="Y")` followed by `StronglyEntanglingLayers` with depth 6 and weights drawn uniformly from [-π, π], 4 / 8 / 12 qubits (72 / 144 / 216 parameters). The output is the raw expectation value ⟨Z₀⟩ ∈ [-1, 1], used directly as the logit of `BCEWithLogitsLoss`.
- **Training:** full-batch gradient statistics at initialization averaged over 8 random initializations; one training run per model (seed 42), 40 epochs, mini-batch 32, Adam lr 0.05.
- **Baseline:** a small classical MLP (2 → 16 → 8 → 1, 193 parameters) trained identically.

### Results

| Model | Params | Init Var(g) | Final test loss | Test accuracy |
|---|---|---|---|---|
| VQC, 4 qubits | 72 | 8.41e-04 | 0.436 | 87.5% |
| VQC, 8 qubits | 144 | 3.83e-05 | 0.451 | 87.5% |
| VQC, 12 qubits | 216 | 1.61e-06 | 0.499 | 88.5% |
| Classical MLP | 193 | 1.26e-04 | 0.043 | 97.9% |

![Experiment 1: training loss curves for the VQC at 4, 8 and 12 qubits and the classical MLP, plus initial gradient statistics versus qubit count](results/exp01_summary.png)

*Figure 1. (a) Training loss over 40 epochs. All VQC runs flatten near 0.44–0.50, far above the MLP (0.04). (b) Initial gradient variance and mean absolute gradient versus qubit count on a log scale (error bars: std over 8 initializations).*

### Findings

- **Exponential gradient collapse.** Var(g) drops **522×** from 4 to 12 qubits (mean |g| drops 27×, 2.13e-02 → 8.0e-04), or 2^(-1.13n) per added qubit. The 2-design prediction for a single ⟨Z₀⟩ gradient is 2^-(n+1), a 256× drop over the same range; the extra factor of about 2 comes from more zero-gradient parameters and stronger data-averaged cancellation.
- **The unscaled readout caps the loss and is the binding constraint.** Because |⟨Z₀⟩| ≤ 1, `BCEWithLogitsLoss` cannot go below ln(1 + e⁻¹) = **0.313**. The VQC test losses (0.436–0.499) level off above this floor, and the MLP logit is unbounded, so the loss comparison is not fair to the VQC. Experiment 2 confirms the readout was the limit: removing the bound drops the loss to 0.079–0.125.
- **Some parameters are dead.** Gates in the last layers cannot influence ⟨Z₀⟩ and carry no gradient signal (zero to numerical precision): 8/72, 31/144 and 73/216 parameters at 4, 8 and 12 qubits.
- **Accuracies are indistinguishable.** 87.5% vs. 88.5% is one test point out of 96.
- **Exact simulation hides the plateau in training.** Adam rescales small gradients, so the 12-qubit model still trains on the exact simulator. With finite shots, gradients of ~1e-3 would need on the order of 10⁶ shots per circuit to resolve.

---

## Experiment 2 — Resolving the readout floor and testing Identity-Block Initialization

**Script:** `experiment_02_identity_blocks.py` · **Metrics:** `results/exp02_metrics.json`

### Setup

- **Readout fix (all runs):** a trainable classical readout `logit = a⟨Z₀⟩ + b`, initialized at `a = 5.0`, `b = 0.0`, trained jointly with the quantum parameters by one Adam optimizer. ⟨Z₀⟩ is never used directly as the logit again.
- **Initializations (same circuit depth, same parameter count 18n):**
  - `standard` — `AngleEmbedding(RY)` + depth-6 `StronglyEntanglingLayers`, weights uniform in [-π, π].
  - `identity` — `AngleEmbedding(RY)` + 3 layers `StronglyEntanglingLayers` + `qml.adjoint(StronglyEntanglingLayers)`, where the two 3-layer blocks have separate trainable tensors that start equal. The 6-layer variational block is the exact identity at initialization, so the circuit outputs cos(x₀) where x₀ is the first input feature. Both inits share the same underlying random draw per seed.
- **Sweep:** qubits 4 / 8 / 12, standard vs. identity, 3 seeds (42, 43, 44) each. Every seed is one initialization and one 40-epoch run (mini-batch 32, Adam lr 0.05, same make_moons split as Experiment 1).
- **Init Var(g):** variance of dLoss/dθ over the quantum parameters (a and b excluded), evaluated on the full training set at initialization. Also logged: the variance of d⟨Z₀⟩/dθ (no readout scale) as a secondary diagnostic.
- **Identity self-check:** the script asserts that the two block tensors are equal and that max |⟨Z₀⟩ − cos x₀| < 1e-5 on the first 64 training samples before training; measured max deviation is 1.5e-06 across the 9 identity runs, and all start at loss 1.762.

### Results (mean over 3 seeds; ± std in `exp02_metrics.json`)

| Init | Qubits | Quantum params | Init Var(g) | Final test loss | Test accuracy | Final readout scale a |
|---|---|---|---|---|---|---|
| Standard | 4 | 72 | 1.75e-02 | 0.096 | 97.2% | 10.6 |
| Identity | 4 | 72 | 3.27e-02 | 0.125 | 95.8% | 8.1 |
| Standard | 8 | 144 | 1.06e-03 | 0.099 | 97.6% | 11.8 |
| Identity | 8 | 144 | 1.43e-02 | 0.103 | 96.9% | 8.4 |
| Standard | 12 | 216 | 4.54e-05 | 0.079 | 97.2% | 11.8 |
| Identity | 12 | 216 | 6.90e-03 | 0.096 | 97.6% | 8.1 |

![Experiment 2: init gradient variance versus qubit count for standard and identity-block initialization, and 12-qubit test loss curves with the Experiment 1 loss floor shown](results/exp02_identity_blocks.png)

*Figure 2. (a) Init Var(g) vs. qubit count (log scale, mean ± std over 3 seeds): standard init decays steeply while identity blocks stay nearly flat. (b) Test loss at 12 qubits; both initializations drop far below the Experiment 1 loss floor (dotted line, 0.313).*

### Findings

- **The scaled readout removes the loss floor.** All six VQC configurations finish at mean test loss 0.079–0.125 (per-seed range 0.068–0.140), well below the 0.313 floor and the 0.44–0.50 of Experiment 1. At 12 qubits, test accuracy rises from 88.5% to 97.2–97.6%, close to the Experiment 1 MLP (97.9%). The optimizer increases the readout scale to a ≈ 8–12 to sharpen predictions.
- **Identity blocks stop the exponential gradient decay at initialization.** Var(g) drops 384× from 4 to 12 qubits for standard init but only 4.7× for identity blocks; at 12 qubits, identity blocks keep **152×** larger Var(g) (per-seed 1.43e-03, 7.92e-03, 1.14e-02). A 12-qubit identity circuit starts exactly at the identity, so its output does not concentrate near zero and its initial gradients stay large.
- **But they do not improve final performance with exact simulation and Adam.** At 12 qubits, identity blocks end at test loss 0.096 vs. 0.079 for standard init and test accuracy 97.6% vs. 97.2% (the accuracy gap is below one test point out of 96). At 4 qubits they are slightly worse (loss 0.125 vs. 0.096) and at 8 qubits they are equal. Adam normalizes gradient magnitude, so larger gradients do not speed up or improve convergence here.
- **Part of the Var(g) gap is readout saturation, not the plateau.** The secondary diagnostic, the variance of d⟨Z₀⟩/dθ at initialization (no readout scale), falls 558× for standard init (6.27e-03 → 1.12e-05) but only 8.8× for identity blocks (1.14e-03 → 1.29e-04); the 12-qubit gap is **11.5×**, not 152×. Because identity circuits output cos(x₀) and the readout starts at a = 5, their initial logits are saturated and the initial loss is high (1.762), which inflates loss gradients relative to standard init.
- **Caveat: the two arms are different circuits, not only different initializations.** In the identity circuit, the third CNOT ring and its inverse are adjacent and always cancel, also after training. That leaves 16 / 32 / 48 effective CNOTs at 4 / 8 / 12 qubits, vs. 24 / 48 / 72 for standard, so differences between the arms mix initialization with circuit structure.
- **Takeaway.** At 12 qubits with a trainable readout and Adam, Identity-Block Initialization fixes vanishing gradients at initialization but gives no payoff in final loss or accuracy. To find a payoff, test settings where gradients are used at their raw scale: finite shots, plain SGD, or larger circuits.

---

## Experiment 3 — Finite-shot measurement noise vs. initialization

**Script:** `experiment_03_shot_noise.py` · **Metrics:** `results/exp03_metrics.json`

### Setup

- **Sweep:** 10 qubits, depth 6, standard vs. identity-block init, training shots ∈ {1024, 128, 16} plus an exact control (PennyLane backprop), 3 seeds (42, 43, 44), 15 epochs, mini-batch 32, Adam lr 0.05.
- **Shared setup with Experiment 2:** same data split, same weight-draw recipe per seed (generator seeded with `seed + 1000·n_qubits`, applied at n = 10 here), same readout `logit = a⟨Z₀⟩ + b` initialized at a = 5, b = 0.
- **Finite-shot gradients:** parameter-shift rule with independent shots for every circuit evaluation (unshifted value plus ±π/2 shifts for each parameter, 361 circuit evaluations per sample). Test loss always uses the exact expectation value.
- **Fast exact binomial sampling.** A ⟨Z₀⟩ estimate from S shots is exactly 2·Binomial(S, p)/S − 1 with p = (1 + ⟨Z₀⟩)/2. `ShiftSimulator` simulates the exact statevector once per batch layer, branches off all parameter-shifted circuits, and then samples the binomial noise; this has the same distribution as running every shifted circuit with S shots, without the cost. The script validates the simulator against PennyLane backprop before the sweep, for both initializations (worst-case max absolute error 7.5e-08, limit 1e-5). Native PennyLane finite-shot parameter-shift would need an estimated ~80 minutes per run; the whole 24-run sweep takes ~5.3 minutes with 5 worker processes.
- **Initial SNR metric:** RMS exact minibatch gradient divided by the RMS shot noise on that gradient, computed over the quantum parameters that can influence ⟨Z₀⟩ at all (133 of 180 for standard init, 151 of 180 for identity; a and b excluded), on the first 4 training minibatches with 16 noise draws each.
- **Finite-shot accuracy:** expected accuracy when each test prediction is read out with S shots, averaged over 200 readout draws. Also reported: accuracy of the final model read out with each shot count, and accuracy read out with the same shots used in training.

### Results (mean ± population std over 3 seeds)

| Init | Training shots | Init SNR | Final test loss | Test acc, exact readout | Test acc, readout with training shots | Test acc, 16-shot readout |
|---|---|---|---|---|---|---|
| Standard | exact | ∞ | 0.196 ± 0.044 | 96.5% | 96.5% | 81.3% |
| Identity | exact | ∞ | 0.187 ± 0.027 | 93.4% | 93.4% | 90.1% |
| Standard | 1024 | 1.82 | 0.232 ± 0.046 | 95.8% | 95.9% | 76.5% |
| Identity | 1024 | 10.31 | 0.209 ± 0.018 | 92.7% | 92.9% | 88.7% |
| Standard | 128 | 0.63 | 0.337 ± 0.008 | 93.8% | 87.4% | 68.9% |
| Identity | 128 | 3.64 | 0.219 ± 0.013 | 91.7% | 91.1% | 88.8% |
| Standard | 16 | 0.21 | 0.542 ± 0.028 | 92.0% | **66.4%** | 66.7% |
| Identity | 16 | 1.28 | 0.282 ± 0.033 | 87.5% | **86.7%** | 86.6% |

![Experiment 3: final test loss versus shots, 16-shot training curves, initial gradient SNR, and accuracy with exact versus finite-shot readout](results/exp03_shot_noise.png)

*Figure 3. (a) Final test loss after 15 epochs vs. shots per circuit (exact readout). (b) Test loss while training with 16 shots; dashed lines are the exact controls. (c) Initial gradient SNR on a log scale; standard init drops below SNR 1 between 1,024 and 128 shots, identity blocks stay above 1 at 16 shots. (d) Final test accuracy with exact readout (filled markers) vs. readout with training shots (open markers).*

### Findings

- **At 16 shots, standard init stalls and identity blocks keep learning.** Standard init ends at test loss 0.542, 2.8× its exact control (0.196), and stays near 0.57 from epoch 4 to 12. Identity blocks end at 0.282, 1.5× their control (0.187). The seed ranges do not overlap (0.502–0.569 vs. 0.242–0.322).
- **Finite-shot readout at 16 shots:** identity blocks hold **86.7%** accuracy, while standard init collapses to **66.4%** (with the same 16-shot readout applied to every trained model: 86.6% vs. 66.7%). The seed std is about 1.5 points for identity and 3.0 points for standard.
- **Exact readout hides the failure.** With exact readout, the 16-shot standard model still scores 92.0% (above the identity model's 87.5%), but its ⟨Z₀⟩ values sit too close to the decision threshold to resolve with few shots. Always report finite-shot readout accuracy.
- **At 128 shots standard init is slower rather than stuck.** It ends at test loss 0.337 vs. 0.219 for identity blocks and is still improving at epoch 15.
- **At 1,024 shots there is no clear difference.** 0.232 vs. 0.209 with overlapping seeds.
- **Initial SNR tracks the damage.** Identity blocks have about 6× higher SNR at every shot count, because their gradients are larger while shot noise is about the same. Standard init drops below SNR 1 between 1,024 and 128 shots; identity blocks stay above 1 even at 16 shots (1.28).
- **Even noise-free training leaves standard init fragile at readout.** The exact controls drop to 81.3% (standard) and 90.1% (identity) under 16-shot readout.
- **Caveat: circuit structure is not controlled.** As in Experiment 2, two CNOT rings of the identity circuit always cancel (40 effective CNOTs vs. 60 for standard at 10 qubits), so this experiment cannot attribute the advantage to initialization alone. Experiment 3b adds the control.
- **Takeaway.** Identity-Block Initialization pays off when shots are scarce (128 or fewer here), not with an exact simulator or 1,024 shots. It reduces shot-noise damage but does not remove it. As in Experiment 2, part of the larger initial gradient comes from the high initial loss of the identity start, not only from avoiding the plateau. **Experiment 3b revises this:** most of the 16-shot advantage comes from the mirrored circuit, not from the initialization, and the gap at 128 shots is smaller than measured here.

---

## Experiment 3b — Is the advantage the start or the circuit?

**Script:** `experiment_03b_circuit_controls.py` · **Metrics:** `results/exp03b_metrics.json`

### Setup

- **Arms:** the two of Experiment 3 (`standard6` and `mirrored_identity`) plus the same mirrored circuit with a random start (`mirrored_random`, the missing control) and with a small-angle start (`mirrored_small`, 0.1× the base draw, as in Experiment 5). All have 180 parameters; `standard6` has 60 CNOTs, the mirrored circuit 40 (its cancelling middle rings are left out).
- **Training:** as in Experiment 3: 10 qubits, no gate noise, parameter-shift gradients, batch 32, Adam lr 0.05, readout a = 5, b = 0. The main setting (16 shots) has 20 seeds (42–61) and 30 epochs; 128 shots and exact gradients have 10 seeds and 15 epochs.
- **Main metric, fixed before the run:** accuracy at epoch 15 of 16-shot training with 16-shot readout. Start effect = identity − random on the mirrored circuit; circuit effect = mirrored − standard 6 with random starts. The two add up to the Experiment 3 gap. Differences are paired by seed with uncorrected 95% t intervals.

### Results (mean ± population std over seeds, epoch 15 unless noted)

| Arm | Init SNR, 16 shots | Test loss, 16 shots | Acc, 16 shots, epoch 15 | Acc, 16 shots, epoch 30 | Acc, 128 shots | Acc, exact training, 16-shot readout |
|---|---|---|---|---|---|---|
| Standard, 6 layers | 0.21 | 0.549 ± 0.050 | 66.0% ± 4.2% | 72.9% ± 7.9% | 90.6% ± 2.1% | 81.7% ± 6.1% |
| Mirrored, identity start | 1.29 | 0.275 ± 0.031 | 86.7% ± 1.4% | 88.8% ± 1.2% | 92.3% ± 2.1% | 90.2% ± 1.5% |
| Mirrored, small-angle start | 1.42 | 0.285 ± 0.037 | 85.8% ± 2.3% | 88.2% ± 1.9% | 93.6% ± 1.9% | 90.4% ± 2.3% |
| Mirrored, random start | 0.26 | 0.333 ± 0.085 | 83.0% ± 6.3% | 86.3% ± 3.8% | 94.0% ± 1.8% | 89.6% ± 1.4% |

| Paired difference (points) | 16 shots, epoch 15 | 16 shots, epoch 30 | 128 shots | Exact training, 16-shot readout |
|---|---|---|---|---|
| Start: identity − random | +3.8 [+0.7, +6.8] | +2.5 [+0.4, +4.5] | −1.7 [−3.1, −0.3] | +0.6 [−0.7, +1.8] |
| Start: small-angle − random | +2.8 [−0.2, +5.9] | +1.9 [−0.2, +3.9] | −0.4 [−2.5, +1.7] | +0.8 [−1.4, +3.0] |
| Circuit: mirrored − standard 6 | +17.0 [+12.4, +21.6] | +13.4 [+8.9, +18.0] | +3.3 [+1.5, +5.1] | +7.9 [+3.3, +12.4] |
| Both: identity − standard 6 | +20.7 [+18.6, +22.9] | +15.9 [+12.1, +19.7] | +1.6 [+0.2, +3.1] | +8.4 [+3.4, +13.5] |

![Experiment 3b: accuracy and test loss during 16-shot training for four arms, accuracy per seed at each shot count, and the separate effects of start and circuit](results/exp03b_summary.png)

*Figure 4. (a) Accuracy with 16-shot readout and (b) test loss during 16-shot training. (c) Accuracy at epoch 15, one dot per seed (the axis does not start at 0). (d) Paired effects of the start and of the circuit, with 95% intervals.*

### Findings

- **Most of the Experiment 3 advantage comes from the circuit.** With 20 seeds the gap between identity and standard 6 is 20.7 points [+18.6, +22.9], confirming Experiment 3 (86.7% vs. 66.4%). The mirrored circuit with a random start already gains 17.0 of them, 82%. The identity start adds 3.8 points [+0.7, +6.8].
- **The identity start mainly speeds up learning and avoids bad runs.** Its lead over the random start is 9.6 points at epoch 5, 3.8 at epoch 15 and 2.5 at epoch 30. The median paired difference at epoch 15 is only 1.8 points: two of the 20 random starts were still below 75%, no identity start was.
- **With more shots the start no longer helps.** At 128 shots the identity start is 1.7 points below the random start [−3.1, −0.3] with higher test loss. With exact gradients it has higher loss in all 10 seeds and no clear accuracy difference.
- **Initial SNR does not explain the circuit effect.** Standard 6 and the randomly started mirrored circuit begin with almost the same 16-shot SNR (0.21 vs. 0.26) but end 17 points apart. There is no gate noise here, so it is not that fewer CNOTs add less noise. Experiment 3c looks for the reason.
- **The standard circuit is fragile even without shot noise in training.** With exact gradients and 16-shot readout it reaches 81.7%, against 89.6% for the randomly started mirrored circuit. Training with 16 shots costs it another 16.9 points, and the mirrored arms 3.1–4.3 (same 10 seeds).
- **The small-angle start is close to the identity start.** It is 0.9 points lower at epoch 15 [−2.1, +0.2]; its lead over the random start is not clear (+2.8 [−0.2, +5.9]).
- **Experiment 3 overstated the gap at 128 shots.** Over 10 seeds the standard test loss is 0.262 (range 0.187–0.324), not 0.337, and the identity arm is only 1.6 points ahead [+0.2, +3.1].
- **Takeaway.** The large few-shot advantage credited to identity-block initialization is mostly an advantage of the mirrored circuit. The start itself helps with very few shots, mainly early in training and by avoiding stuck runs. Evidence is still one easy dataset.

### Method notes

- `TwoSidedSimulator` combines the states after each rotation layer with the unitary that remains after it, so no shifted circuit is simulated. It is about 10× faster than `ShiftSimulator` and matches PennyLane to 1.6e-06 in single precision (limit 1e-5).
- It uses the Experiment 3 weights and shot-noise seeds. Exact-gradient standard training reproduces the saved Experiment 3 losses to 1e-5; 16-shot runs match for the first epochs and then drift apart, because one shot rounded differently changes everything after it.
- 160 runs take about 15 minutes with 5 workers, above the 5-minute target; more workers do not help because they compete for memory bandwidth.

---

## Experiment 3c — Why does the mirrored circuit train better?

**Script:** `experiment_03c_circuit_ablation.py` · **Metrics:** `results/exp03c_metrics.json`

### Setup

- **Arms:** six circuits with 6 rotation layers (180 parameters), all with random starts. R is a rotation layer, a number is a ring of 10 CNOTs with that range, ⁻¹ its inverse. The first five form a ladder from the standard to the mirrored circuit of Experiment 3b, changing one feature per step. The sixth is mirrored but keeps 60 CNOTs.
- **Training:** as in Experiment 3b: 10 qubits, no gate noise, 15 epochs; 16-shot training with 20 seeds (42–61) and exact training with 10. The standard and mirrored arms reproduce their Experiment 3b runs exactly.
- **Main metric, fixed before the run:** accuracy at epoch 15 with 16-shot readout. Differences are paired by seed with uncorrected 95% t intervals.
- **Predictions written before the run:** if fewer CNOTs help, accuracy rises with every removed ring. If mirroring helps, both mirrored circuits do well.
- **Local share** (added after seeing the results): Z₀, evolved back through the circuit, is a sum of Pauli strings. The local share is the squared weight on strings that involve at most 3 of the 10 qubits; 0.35% means fully scrambled.

### Results (mean ± population std over seeds, epoch 15)

| Arm | Circuit | CNOTs | Acc, 16 shots | Runs below 75% | Acc, exact training, 16-shot readout | Local share, start → end | SNR, epoch 1 → 15 |
|---|---|---|---|---|---|---|---|
| 6 rings (standard) | R 1 R 2 R 3 R 4 R 5 R 6 | 60 | 66.0% ± 4.2% | 19/20 | 81.7% ± 6.1% | 0.3% → 2.9% | 0.20 → 0.19 |
| 5 rings | R 1 R 2 R 3 R 4 R 5 R | 50 | 70.7% ± 7.6% | 13/20 | 85.3% ± 6.7% | 0.4% → 10.5% | 0.18 → 0.27 |
| 4 rings, ranges 1-2-3-4 | R 1 R 2 R R 3 R 4 R | 40 | 75.5% ± 7.5% | 9/20 | 88.1% ± 1.7% | 0.3% → 17.0% | 0.20 → 0.27 |
| 4 rings, ranges 1-2-2-1 | R 1 R 2 R R 2 R 1 R | 40 | 69.0% ± 6.5% | 15/20 | 84.8% ± 4.9% | 0.4% → 8.7% | 0.19 → 0.22 |
| 4 rings, mirrored | R 1 R 2 R R 2⁻¹ R 1⁻¹ R | 40 | 83.0% ± 6.3% | 2/20 | 89.6% ± 1.4% | 2.3% → 45.1% | 0.24 → 0.33 |
| 6 rings, mirrored | R 1 R 2 R 3 R 3⁻¹ R 2⁻¹ R 1⁻¹ | 60 | 65.4% ± 2.7% | 20/20 | 79.4% ± 5.1% | 0.4% → 1.9% | 0.20 → 0.19 |

| Paired difference (points) | 16-shot training | Exact training, 16-shot readout |
|---|---|---|
| Drop the final ring | +4.7 [+0.1, +9.4] | +3.6 [−3.5, +10.7] |
| Drop one more ring | +4.8 [−1.3, +10.9] | +2.8 [−2.2, +7.7] |
| Use ranges 1-2-2-1 | −6.5 [−11.3, −1.7] | −3.3 [−7.2, +0.5] |
| Invert the second half | +14.0 [+8.8, +19.1] | +4.9 [+1.3, +8.4] |
| All four steps | +17.0 [+12.4, +21.6] | +7.9 [+3.3, +12.4] |
| Mirror at 60 CNOTs | −0.5 [−3.1, +2.0] | −2.3 [−8.5, +3.9] |
| Mirrored: 40 vs. 60 CNOTs | +17.5 [+14.3, +20.8] | +10.2 [+7.0, +13.4] |

| Head-start test (new seeds, 16 shots) | Accuracy | Runs below 75% |
|---|---|---|
| Mirrored, scrambled start | 76.0% ± 9.7% | 9/20 |
| Mirrored, slightly local start | 82.8% ± 5.6% | 2/20 |
| 1-2-2-1 circuit, same scrambled angles | 68.6% ± 5.3% | 17/20 |

![Experiment 3c: accuracy during 16-shot training for six circuits, share of the signal on few qubits after training, accuracy per seed, and the effect of each circuit change](results/exp03c_summary.png)

*Figure 5. (a) Accuracy during 16-shot training. (b) Share of the measured signal on at most 3 qubits after training, one dot per seed; dotted lines show the mean before training. (c) Accuracy at epoch 15, one dot per seed (the axis does not start at 0). (d) Paired effect of each circuit change, with 95% intervals.*

### Findings

- **It takes both: mirrored rings and few of them.** At the same 40 CNOTs, inverting the second half gains 14.0 points [+8.8, +19.1]. With 60 CNOTs, mirroring gains nothing (−0.5 [−3.1, +2.0]). Neither prediction explains this alone.
- **Fewer rings also help without mirroring, but less.** Going from 6 to 4 rings with ranges 1-2-3-4 gains 9.6 points [+5.1, +14.0]. The ranges matter too: 1-2-2-1 is 6.5 points worse than 1-2-3-4 [−11.3, −1.7].
- **Most of the difference is resistance to shot noise.** Training with 16 shots instead of exact gradients costs the 40-CNOT mirrored circuit 3.6 points and every other circuit 13–17 (same 10 seeds). With exact training the circuits are closer: 89.6% vs. 79.4–88.1%.
- **Successful runs unscramble the circuit.** Almost all random starts are fully scrambled. Runs that reach high accuracy end with much of the signal on few qubits; stuck runs stay scrambled (rank correlation between final local share and accuracy 0.91 over 120 runs). This is a correlation: the local share may be a result of learning rather than its cause, and within the 40-CNOT mirrored arm it does not predict accuracy (0.00).
- **The mirrored circuit often starts slightly less scrambled.** Its mean local share at the start is 2.3%, against 0.3–0.4% for the others. 14 of its 20 starts are above 0.5%, against 0–3 of 20 elsewhere.
- **That head start explains part of the advantage.** In a follow-up on new seeds with the prediction written first, mirrored circuits with a slightly local start end 6.9 points above those with a scrambled start [+1.6, +12.1]. The evidence is moderate: a rank test gives p = 0.057. From scrambled starts the mirrored circuit still beats the 1-2-2-1 circuit with the same angles by 7.4 points [+1.7, +13.1]. **Experiment 3e revises this:** with the scrambling set directly, removing the head start changes the gap little.
- **The halves do not learn to cancel.** After training, paired rotation layers are no closer to being inverses of each other than at the start, so the circuit does not train itself towards the identity.
- **SNR follows rather than predicts.** All arms start at SNR 0.18–0.24. It rises to 0.33 in the mirrored circuit and stays at 0.19 in the two 60-CNOT circuits.
- **Takeaway.** With few shots, use few CNOT rings and let the second half undo the first. A plausible reason, only partly tested, is that such a circuit scrambles the measured signal less, so learning gets going before shot noise buries it. The head start accounts for at most about half of the gap to the matched 1-2-2-1 circuit (14.0 points overall, 7.4 from scrambled starts, measured on different seeds). Evidence is one dataset, one size (10 qubits) and one depth; Experiment 3d repeats it on new seeds and at other sizes and depths, and Experiment 3e tests the head start directly.

### Method notes

- `--analyze-only` recomputes statistics, local shares and the figure from the saved runs; `--validate-only` checks the simulator against PennyLane (worst error 7.2e-07).
- The sweep has 180 runs (about 9 minutes with 5 workers); the head-start test adds 60 runs (about 3 minutes).
- The head-start test draws 150 new starts (seeds from 1000) and takes the first 20 with a local share below 0.5% and the first 20 above 1%. Each group is 39% of all starts.
- The cost of 16-shot training, the 6-to-4-ring difference, the rank statistics and the check for cancelling halves were computed separately from `exp03c_metrics.json`; the script does not print them.

---

## Experiment 3d — Does the advantage hold at other sizes and depths?

**Script:** `experiment_03d_size_depth.py` · **Metrics:** `results/exp03d_metrics.json`

### Setup

- **Arms:** the standard circuit, the mirrored circuit, and a matched circuit with the same CNOT ring ranges as the mirrored one but without the inversion (the 1-2-2-1 circuit of Experiment 3c). With L rotation layers, the last two have L − 2 rings and the standard circuit L.
- **Conditions:** 6, 8, 10 and 12 qubits at 6 layers; 4, 6 and 8 layers at 10 qubits. Random starts, no gate noise, training as in Experiment 3c.
- **Seeds:** 62–81 for 16-shot training, 62–71 for exact training. None were used before, so the 10-qubit, 6-layer case is an independent repeat of Experiment 3c.
- **Main metric, fixed before the run:** accuracy at epoch 15 of 16-shot training with 16-shot readout, paired by seed, uncorrected 95% t intervals.
- **Predictions written before the run:** the mirrored circuit wins clearly again at 10 qubits and 6 layers; there is no clear advantage at 6 qubits and a clear one at 12; its lead over the matched circuit disappears at 8 layers and is smaller at 4 layers than at 6.

### Results (16-shot training and readout, mean ± population std over 20 seeds, epoch 15)

| Qubits | Layers | CNOTs, standard / other two | Standard | Matched | Mirrored | Runs below 75% (standard / matched / mirrored) |
|---|---|---|---|---|---|---|
| 6 | 6 | 36 / 24 | 89.2% ± 0.9% | 88.8% ± 1.1% | 88.4% ± 1.1% | 0 / 0 / 0 of 20 |
| 8 | 6 | 48 / 32 | 80.0% ± 2.8% | 82.8% ± 3.7% | 84.8% ± 2.9% | 0 / 0 / 0 of 20 |
| 10 | 6 | 60 / 40 | 67.5% ± 6.3% | 71.4% ± 7.7% | 80.7% ± 7.3% | 18 / 14 / 4 of 20 |
| 12 | 6 | 72 / 48 | 54.6% ± 1.2% | 60.6% ± 9.9% | 81.5% ± 8.3% | 20 / 17 / 2 of 20 |
| 10 | 4 | 40 / 20 | 73.7% ± 6.3% | 81.3% ± 5.6% | 85.5% ± 1.7% | 12 / 2 / 0 of 20 |
| 10 | 8 | 80 / 60 | 65.4% ± 1.1% | 65.9% ± 1.8% | 65.1% ± 1.0% | 20 / 20 / 20 of 20 |

| Qubits | Layers | Mirrored − matched, 16 shots | Mirrored − standard, 16 shots | Mirrored − matched, exact training | Mirrored starts less scrambled |
|---|---|---|---|---|---|
| 6 | 6 | −0.4 [−1.1, +0.3] | −0.8 [−1.6, +0.0] | −0.4 [−1.5, +0.7] | 0/20 (matched: 0/20) |
| 8 | 6 | +2.0 [−0.1, +4.2] | +4.8 [+3.0, +6.6] | +0.9 [−1.9, +3.7] | 4/20 (matched: 1/20) |
| 10 | 6 | +9.3 [+3.9, +14.7] | +13.1 [+8.3, +17.9] | +4.3 [+0.5, +8.1] | 10/20 (matched: 4/20) |
| 12 | 6 | +20.9 [+13.9, +28.0] | +26.9 [+22.7, +31.1] | +1.8 [−1.0, +4.6] | 17/20 (matched: 2/20) |
| 10 | 4 | +4.1 [+0.9, +7.4] | +11.7 [+8.9, +14.6] | +1.6 [−0.7, +4.0] | 18/20 (matched: 16/20) |
| 10 | 8 | −0.8 [−1.8, +0.2] | −0.3 [−0.9, +0.4] | +0.1 [−0.5, +0.8] | 0/20 (matched: 0/20) |

![Experiment 3d: 16-shot accuracy of the standard, matched and mirrored circuits by number of qubits and by depth, and the paired advantage of the mirrored circuit in each condition](results/exp03d_summary.png)

*Figure 6. Accuracy after 16-shot training (a) by number of qubits and (b) by depth, one dot per seed, lines connect the means (axes do not start at 0). (c, d) Paired advantage of the mirrored circuit over the matched and the standard circuit, with 95% intervals.*

### Findings

- **The advantage repeats on new seeds, but smaller.** At 10 qubits and 6 layers the mirrored circuit leads the matched one by 9.3 points [+3.9, +14.7]; Experiment 3c found 14.0. Over all 40 seeds it is 11.6 [+8.0, +15.2], and 15.1 [+11.8, +18.3] over the standard circuit.
- **It grows with the number of qubits.** Against the matched circuit it is absent at 6 qubits, unclear at 8 (+2.0 [−0.1, +4.2]) and 20.9 points at 12 [+13.9, +28.0], which is 11.6 more than at 10 [+3.0, +20.3].
- **The mirrored circuit keeps most of its accuracy as circuits get wider.** From 6 to 12 qubits it falls from 88.4% to 81.5%. The standard circuit falls from 89.2% to 54.6%, close to guessing, and the matched one to 60.6%.
- **The advantage has a depth limit.** At 8 layers it is gone (−0.8 [−1.8, +0.2]): all three circuits stay near 65% and none of the 60 runs reaches 75%. Mirroring does not rescue a circuit with 3 rings per half.
- **The shallowest mirrored circuit is the best one at 10 qubits.** With 4 layers and 20 CNOTs it reaches 85.5%, with little spread. Its lead over the matched circuit is 4.1 points [+0.9, +7.4]. That is less than at 6 layers, as predicted, but the difference is not clear (−5.1 [−11.3, +1.0]).
- **At 12 qubits the gap is specific to few-shot training.** With exact gradients the mirrored circuit is only 1.8 points ahead of the matched one [−1.0, +4.6]. Training with 16 shots costs it 10.5 points, the other two 26–28.
- **The advantage appears where the mirrored circuit starts less scrambled.** At 6 qubits and at 8 layers all its random starts are fully scrambled and it has no advantage. At 8, 10 and 12 qubits 4, 10 and 17 of 20 starts are less scrambled than that, and the advantage grows in the same order. At 4 layers most matched starts are also less scrambled, and the gap is small. This fits the head-start explanation of Experiment 3c, but it rests on six conditions, and Experiment 3e shows that the head start is not the main cause. Within the 12-qubit arm the starting value does not predict accuracy (rank correlation 0.11).
- **Two details of Experiment 3c do not repeat exactly.** Training with 16 shots cost the mirrored circuit 3.6 points there and 9.6 here (6.6 [3.7, 9.5] over 20 seeds), because 4 of 20 runs got stuck instead of 2. Its final local share did not predict accuracy there (0.00) but does here (0.72).
- **Takeaway.** With few shots and random starts, use a shallow mirrored circuit; the benefit grows with the number of qubits and is lost once each half has 3 CNOT rings (tested at 10 qubits). Evidence is still one easy dataset and 15 epochs, so circuits that are only slow are not separated from circuits that are stuck.

### Method notes

- `TwoSidedSimulator` (Experiments 3b and 3c) is used up to 10 qubits. `ForwardSimulator` gives the same values and takes 380 ms instead of 800 ms per training step at 12 qubits. Both were compared at all six conditions (largest difference 1.4e-06), and the script checks the one it uses against PennyLane (worst error 1.1e-06, limit 1e-5). Exact training with seed 42 reproduces Experiment 3c to 1e-06.
- 540 runs took 53 minutes with 5 workers, far above the 5-minute target; most of it is the 12-qubit condition. `--analyze-only` redoes statistics and figure from the saved runs; `--validate-only` checks the simulator and times single runs.
- "Less scrambled" means a local share above 1.5 times the fully scrambled value (17%, 2.7%, 0.35% and 0.04% at 6, 8, 10 and 12 qubits). At 6 qubits this measure is coarse, because 3 of 6 qubits is not very local.
- The pooled values, start counts, rank correlations and the cost of 16-shot training were computed separately from the metrics files; the script does not print them.

---

## Experiment 3e — Does a less scrambled start cause the advantage?

**Script:** `experiment_03e_start_scrambling.py` · **Metrics:** `results/exp03e_metrics.json`

### Setup

- **Idea:** in Experiments 3c and 3d the mirrored circuit won where its random starts were less scrambled. That is only a correlation, so here the scrambling is set directly. From each random start, the angles move along the gradient of the local share (the part of the measured signal on at most 3 qubits, see Experiment 3c) until it reaches a chosen value. This takes average changes of only 0.01–0.10 rad.
- **Arms:** the mirrored and the matched circuit of Experiment 3d (same CNOT ranges, second half not inverted), 6 layers, no gate noise, 16-shot training and readout, 15 epochs. Circuit, seed, data order and shot-noise stream stay the same across starts.
- **Seeds:** 82–101 at 10 qubits, 82–93 at 12 qubits, none used before.
- **Control:** a random change of the angles, as large as the one that sets 5% (matched) or fully scrambled (mirrored). It barely moves the local share.
- **Predictions written before the run:** if the start matters, accuracy rises with the local share in both circuits and the random change does nothing. If the start explains the whole advantage, both circuits do equally well at equal local share.
- **Statistics:** accuracy at epoch 15, paired by seed, uncorrected 95% t intervals.

### Results (16-shot training and readout, mean ± population std over seeds, epoch 15)

| Qubits | Local share of the start | Matched | Mirrored | Runs below 75% (matched / mirrored) | Mirrored − matched (points) |
|---|---|---|---|---|---|
| 10 | random start | 65.9% ± 4.2% | 77.7% ± 9.2% | 19 / 8 of 20 | +11.8 [+6.4, +17.2] |
| 10 | random start + random change | 70.6% ± 7.1% | 80.4% ± 7.0% | 14 / 4 of 20 | +9.8 |
| 10 | set to 0.35% (fully scrambled) | 67.0% ± 4.6% | 76.2% ± 9.0% | 19 / 8 of 20 | +9.2 [+4.8, +13.6] |
| 10 | set to 1% | 71.9% ± 7.1% | 78.3% ± 8.5% | 14 / 7 of 20 | +6.4 [+1.1, +11.7] |
| 10 | set to 5% | 78.5% ± 6.8% | 83.4% ± 4.7% | 5 / 2 of 20 | +4.9 [+1.1, +8.6] |
| 12 | set to 0.04% (fully scrambled) | 58.7% ± 8.1% | 79.6% ± 8.0% | 11 / 2 of 12 | +20.9 [+12.5, +29.3] |
| 12 | set to 0.5% | 68.4% ± 12.7% | 78.0% ± 12.1% | 7 / 3 of 12 | +9.6 [−2.5, +21.6] |

| Effect of the start (points) | Matched | Mirrored |
|---|---|---|
| 10 qubits: 1% − scrambled | +4.9 [+1.0, +8.9] | +2.1 [−2.6, +6.8] |
| 10 qubits: 5% − scrambled | +11.5 [+7.6, +15.5] | +7.2 [+3.1, +11.4] |
| 10 qubits: random change − random start | +4.7 [+0.9, +8.5] | +2.7 [−0.5, +5.8] |
| 12 qubits: 0.5% − scrambled | +9.7 [+1.0, +18.3] | −1.7 [−11.6, +8.3] |

![Experiment 3e: 16-shot accuracy of the matched and mirrored circuits for starts with a set local share at 10 and 12 qubits, local share during training, and paired effects of start and circuit](results/exp03e_summary.png)

*Figure 7. Accuracy after 16-shot training for starts with a set local share at (a) 10 and (b) 12 qubits, one dot per seed (axes do not start at 0). (c) Median local share during training at 10 qubits. (d) Paired effects of the start and of the circuit, with 95% intervals.*

### Findings

- **A less scrambled start does cause better training.** At 10 qubits, going from a fully scrambled start to 5% raises accuracy by 11.5 points in the matched circuit [+7.6, +15.5] and by 7.2 in the mirrored one [+3.1, +11.4].
- **But it does not explain the mirrored advantage.** From equally scrambled starts the mirrored circuit still leads by 9.2 points at 10 qubits [+4.8, +13.6] and by 20.9 at 12 [+12.5, +29.3]. With random starts the lead at 10 qubits is 11.8, so removing the head start takes away 2.6 points, which is not clearly different from zero [−2.9, +8.2].
- **A strong head start narrows the gap but does not close it.** With both circuits at 5% the mirrored one leads by 4.9 points [+1.1, +8.6], 6.9 less than with random starts [+0.4, +13.4]. That is far less scrambled than its usual random start (median 0.6%).
- **One prediction failed: the random change also helped.** It raised the matched circuit by 4.7 points [+0.9, +8.5] although its local share did not move (mirrored: +2.7 [−0.5, +5.8]). Results are that sensitive to the exact angles, or the random starts of these seeds were unlucky. Compared with this control instead of the scrambled start, 5% still gains 8.0 points in the matched circuit [+2.9, +13.1].
- **At 12 qubits the effect of the start is uncertain.** Raising the share to 0.5% helps the matched circuit (+9.7 [+1.0, +18.3]) but not the mirrored one (−1.7 [−11.6, +8.3]). With 12 seeds the remaining gap of 9.6 points is not clear either [−2.5, +21.6].
- **The mirrored circuit gets out of the scrambled state by itself.** From fully scrambled starts at 10 qubits its median local share rises to 36% within 15 epochs; the matched circuit stays at 0.4%. Even from a 5% start, the matched circuit first falls back to 1.3% before it recovers.
- **A possible reason: the way out is shorter.** At equally scrambled starts, the local share of the mirrored circuit reacts about twice as strongly to the angles (gradient norm 1.97×, p = 8e-05), and a 5% start is about a third closer (0.64×, p = 2e-04). This was measured after seeing the results, and within each circuit neither number clearly predicts which runs succeed.
- **Takeaway.** The start matters, but the mirrored circuit wins mainly because of how it trains, not because of where it starts. This corrects the reading of Experiments 3c and 3d, which gave the head start a larger role. Evidence is one easy dataset, 16 shots and 6 layers; Experiment 3f repeats the comparison of the circuits on three more datasets.

### Method notes

- The gradient-based setting of the local share is accurate to 2%. An independent function from Experiment 3d gives the same values, and the simulator matches PennyLane to 7.4e-07.
- The comparison with the random change and the reaction of the local share to the angles were added after seeing the results. Both are computed by the script and marked as such in its docstring.
- Setting a start changes the angles in a chosen direction, so it may change other properties too. The first-step SNR rises only from 0.22 to 0.31 (matched) and from 0.23 to 0.35 (mirrored) between scrambled and 5% starts.
- 248 runs took 40 minutes with 5 workers, above the 5-minute target; setting the 12-qubit starts takes about 10 of them. `--analyze-only` redoes statistics and figure from the saved runs; `--validate-only` checks the simulator.
- Median local shares during training, first-step SNR and the rank correlations were computed separately from the metrics file; the script does not print them.

---

## Experiment 3f — Does the advantage hold on other data?

**Script:** `experiment_03f_other_datasets.py` · **Metrics:** `results/exp03f_metrics.json`

### Setup

- **Datasets:** circles (2 features, repeated over the qubits like two moons), breast cancer and handwritten digits 3 vs. 8 (both real, from scikit-learn; principal components, one per qubit), plus two moons as a control. Each has 240 samples (120 per class), 144 for training and 96 for testing. On the real datasets more qubits also mean more features.
- **How they were chosen:** a pilot trained only the standard circuit with exact gradients, to check that the data can be learned. The matched and mirrored circuits were not run before the script and its predictions were written.
- **Arms:** the standard, matched and mirrored circuits of Experiment 3d with 6 layers, random starts and no gate noise, at 6, 8 and 10 qubits.
- **Seeds:** 102–121 for 16-shot training, 102–111 for exact training, none used before. A seed gives the same starting angles on every dataset, so the datasets are not independent repeats; the mean over the new datasets is therefore taken per seed.
- **Main metric, fixed before the run:** accuracy at epoch 15 of 16-shot training with 16-shot readout, paired by seed, uncorrected 95% t intervals.
- **Predictions written before the run:** at 10 qubits the mirrored circuit beats both others on every new dataset; there is no clear advantage at 6 qubits; with exact training the advantage is smaller. If it needed repeated features, it would appear on circles but not on the real datasets.

### Results (16-shot training and readout, mean ± population std over 20 seeds, epoch 15)

| Dataset | Qubits | Standard | Matched | Mirrored | Runs below 75% (standard / matched / mirrored) |
|---|---|---|---|---|---|
| Two moons (control) | 6 | 89.4% ± 0.7% | 88.5% ± 1.2% | 88.6% ± 1.0% | 0 / 0 / 0 of 20 |
| Two moons (control) | 8 | 80.3% ± 2.5% | 81.2% ± 3.6% | 84.9% ± 2.7% | 0 / 0 / 0 of 20 |
| Two moons (control) | 10 | 67.7% ± 5.0% | 69.2% ± 7.1% | 79.7% ± 7.5% | 17 / 15 / 6 of 20 |
| Circles | 6 | 85.2% ± 1.3% | 84.8% ± 1.6% | 85.4% ± 2.4% | 0 / 0 / 0 of 20 |
| Circles | 8 | 75.5% ± 4.9% | 75.7% ± 4.4% | 81.2% ± 5.7% | 13 / 10 / 5 of 20 |
| Circles | 10 | 60.4% ± 1.9% | 60.6% ± 2.9% | 77.4% ± 10.0% | 20 / 20 / 7 of 20 |
| Breast cancer | 6 | 81.3% ± 4.1% | 88.1% ± 4.8% | 89.1% ± 2.6% | 1 / 1 / 0 of 20 |
| Breast cancer | 8 | 67.5% ± 7.8% | 74.8% ± 10.6% | 83.1% ± 9.9% | 16 / 12 / 5 of 20 |
| Breast cancer | 10 | 54.8% ± 6.1% | 53.8% ± 2.4% | 77.2% ± 14.4% | 19 / 20 / 8 of 20 |
| Digits 3 vs. 8 | 6 | 85.8% ± 2.9% | 87.5% ± 3.1% | 89.5% ± 2.4% | 0 / 0 / 0 of 20 |
| Digits 3 vs. 8 | 8 | 72.4% ± 7.8% | 79.9% ± 9.9% | 85.0% ± 5.8% | 14 / 7 / 1 of 20 |
| Digits 3 vs. 8 | 10 | 55.0% ± 2.7% | 61.1% ± 9.8% | 74.8% ± 14.3% | 20 / 16 / 8 of 20 |

| Dataset | Qubits | Mirrored − matched, 16 shots | Mirrored − standard, 16 shots | Mirrored − matched, exact training |
|---|---|---|---|---|
| Two moons (control) | 6 | +0.0 [−0.8, +0.9] | −0.8 [−1.3, −0.3] | −0.1 [−0.7, +0.5] |
| Two moons (control) | 8 | +3.7 [+1.8, +5.7] | +4.6 [+2.9, +6.3] | +1.5 [−1.2, +4.1] |
| Two moons (control) | 10 | +10.5 [+6.7, +14.2] | +12.0 [+7.7, +16.2] | +2.4 [−0.5, +5.3] |
| Circles | 6 | +0.6 [−0.9, +2.1] | +0.2 [−0.9, +1.3] | +0.4 [−0.6, +1.3] |
| Circles | 8 | +5.5 [+1.9, +9.1] | +5.7 [+2.1, +9.2] | +2.8 [+0.7, +4.8] |
| Circles | 10 | +16.8 [+11.8, +21.8] | +17.0 [+11.8, +22.1] | +2.0 [−1.5, +5.6] |
| Breast cancer | 6 | +1.0 [−1.9, +3.9] | +7.8 [+5.4, +10.2] | +1.9 [−1.4, +5.2] |
| Breast cancer | 8 | +8.3 [+1.7, +15.0] | +15.6 [+8.7, +22.5] | +1.2 [−5.7, +8.1] |
| Breast cancer | 10 | +23.3 [+16.5, +30.2] | +22.4 [+14.4, +30.4] | −1.6 [−6.4, +3.2] |
| Digits 3 vs. 8 | 6 | +2.0 [−0.3, +4.4] | +3.7 [+1.7, +5.8] | +2.4 [−0.4, +5.1] |
| Digits 3 vs. 8 | 8 | +5.1 [+0.5, +9.7] | +12.6 [+7.1, +18.1] | +0.5 [−2.2, +3.3] |
| Digits 3 vs. 8 | 10 | +13.7 [+3.8, +23.7] | +19.8 [+12.4, +27.3] | −1.1 [−4.9, +2.6] |
| **Mean of the three new datasets** | 6 | +1.2 [−0.3, +2.7] | +3.9 [+2.9, +5.0] | +1.5 [−0.3, +3.4] |
| **Mean of the three new datasets** | 8 | +6.3 [+3.1, +9.6] | +11.3 [+7.5, +15.1] | +1.5 [−0.4, +3.4] |
| **Mean of the three new datasets** | 10 | +17.9 [+12.1, +23.8] | +19.7 [+14.5, +25.0] | −0.2 [−2.1, +1.7] |

![Experiment 3f: 16-shot accuracy of the standard, matched and mirrored circuits on four datasets by number of qubits, and the paired advantage of the mirrored circuit on each](results/exp03f_summary.png)

*Figure 8. (a–d) Accuracy after 16-shot training by number of qubits on each dataset, one dot per seed, lines connect the means (axes do not start at 0). (e, f) Paired advantage of the mirrored circuit over the matched and the standard circuit, with 95% intervals.*

### Findings

- **The advantage holds on all three new datasets.** At 10 qubits with 16 shots, the mirrored circuit beats the matched one by 16.8 points on circles [+11.8, +21.8], 23.3 on breast cancer [+16.5, +30.2] and 13.7 on digits [+3.8, +23.7]. The two-moons control gives 10.5 [+6.7, +14.2], in line with Experiments 3c–3e.
- **It does not depend on repeated features.** It is present on both real datasets, where every qubit carries its own feature.
- **On average it is larger on the new data than on two moons.** The mean lead over the matched circuit is 17.9 points [+12.1, +23.8], 7.5 more than on two moons [+1.7, +13.3].
- **It grows with the number of qubits on every dataset.** The mean lead over the matched circuit is 1.2 points at 6 qubits (not clear), 6.3 at 8 and 17.9 at 10.
- **It is resistance to shot noise during training.** With exact training the mirrored and matched circuits are level at 10 qubits (−0.2 [−2.1, +1.7]). Training with 16 shots instead costs the matched circuit 23–31 points on the new data and the mirrored one 7–13.
- **One prediction was only half right.** At 6 qubits there is no clear lead over the matched circuit, but the mirrored circuit beats the standard one on breast cancer (+7.8 [+5.4, +10.2]) and digits (+3.7 [+1.7, +5.8]). On breast cancer the matched circuit does almost as well (+6.8 over standard), so there it comes mostly from having fewer CNOT rings, not from mirroring.
- **The mirrored circuit is still unreliable.** At 10 qubits 7–8 of its 20 runs stay below 75% on each new dataset. The other two circuits fail in 16–20 of 20 runs and stay at 54–61%, close to guessing.
- **Successful runs concentrate the signal on few qubits here too.** At 10 qubits the median local share ends at 40–69% in the mirrored circuit and at about 0.4–0.5% (fully scrambled) in the other two.
- **This is not an advantage over classical models.** An RBF support vector machine with default settings reaches 94.8–97.9% on the same inputs, above every circuit trained and read out with 16 shots. On the real datasets logistic regression alone reaches 96.9–97.9%.
- **Takeaway.** The few-shot advantage of the mirrored circuit is not specific to two moons: it appears on four datasets, two of them real, and grows from 6 to 10 qubits. Still open: 12 qubits and other depths on the new data, one fixed split per dataset, and whether the failed runs are stuck or only slow after 15 epochs.

### Method notes

- The two-moons runs use the data and shot streams of Experiment 3d; seed 62 reproduces its saved runs exactly at 8 and 10 qubits. The simulator matches PennyLane to 8.1e-07 on all datasets.
- Scaling and principal components are fitted on the training set only, and no test sample also occurs in the training set. The real datasets have a few outliers (up to 8.8 standard deviations), which wrap around as rotation angles; they were not clipped.
- XOR and digits 4 vs. 9 were also in the pilot and were left out as easier variants.
- 1,080 runs took 19 minutes with 5 workers, above the 5-minute target. `--analyze-only` redoes statistics and figure from the saved runs; `--validate-only` checks the simulator and times single runs.
- The comparison with the two-moons lead and the cost of 16-shot training (first 10 seeds) were computed separately from the metrics file; the script does not print them.

---

## Experiment 4 — Depolarizing gate noise vs. initialization

**Script:** `experiment_04_hardware_noise.py` · **Metrics:** `results/exp04_metrics.json`

### Setup

- **Sweep:** 6 qubits, depth 6, standard vs. identity-block init, depolarizing gate noise p ∈ {0, 0.005, 0.01, 0.02}, 3 seeds (42, 43, 44), 20 epochs, mini-batch 32, Adam lr 0.05. Test metrics are evaluated at epochs 1, 5, 10, 15 and 20.
- **Simulator:** PennyLane `default.mixed` density-matrix simulator in complex64 (`c_dtype=np.complex64`, `r_dtype=np.float32`) with backprop through the density matrix. The manual gate-by-gate circuit matches `StronglyEntanglingLayers` / `qml.adjoint` at p = 0 (max error 9.2e-08), and the identity arm matches cos x₀ to 9.5e-07.
- **Noise model:** single-qubit depolarizing noise (X/Y/Z each with probability p/3) after every single-qubit gate — the 6 encoding RY gates and all 36 Rot gates — and two-qubit depolarizing noise (15 non-identity two-qubit Paulis each with probability p/15) after every CNOT (36 per circuit). Both arms have the same 108 quantum parameters and the same 78 noisy gates (6 CNOT rings).
- **Identity arm under noise:** the inverse block is made of noisy gates too, so it no longer cancels the forward block exactly. The script logs max |⟨Z₀⟩ − cos x₀| at initialization: 9.5e-07 at p = 0, then 0.24–0.29, 0.42–0.49 and 0.66–0.74 at p = 0.005, 0.01 and 0.02.
- **Shared setup with Experiments 2–3:** same make_moons split, same weight-draw recipe per seed (generator seeded with `seed + 1000·n_qubits`, n = 6 here), same readout `logit = a⟨Z₀⟩ + b` initialized at a = 5, b = 0.
- **Init Var(g):** variance of dLoss/dθ over the 108 quantum parameters at initialization on the full training set (a, b excluded). Also logged: mean |g| and the variance of d⟨Z₀⟩/dθ.
- **Validation:** PennyLane 0.38 `qml.DepolarizingChannel` takes one wire only, so the two-qubit channel uses `qml.QubitChannel` with 16 explicit Kraus operators. complex64 agrees with complex128 at p = 0.02 to 1.2e-06 in expectation value and 8.9e-07 in gradient. `--timing-check` runs this validation and one epoch at p = 0 and p = 0.02 without writing results.

### Results (mean ± population std over 3 seeds)

| Init | Noise p | Init Var(g) | Init mean abs(g) | Final test loss | Test accuracy | Final readout scale a |
|---|---|---|---|---|---|---|
| Standard | 0 | 6.37e-03 ± 1.4e-03 | 6.08e-02 | 0.094 ± 0.012 | 97.2% ± 0.5% | 8.54 |
| Identity | 0 | 1.66e-02 ± 3.4e-03 | 4.40e-02 | 0.147 ± 0.012 | 96.9% ± 0.9% | 6.57 |
| Standard | 0.005 | 2.92e-03 ± 5.9e-04 | 4.11e-02 | 0.128 ± 0.010 | 96.9% ± 0.9% | 8.99 |
| Identity | 0.005 | 8.67e-03 ± 2.1e-03 | 3.13e-02 | 0.164 ± 0.006 | 95.5% ± 1.0% | 7.14 |
| Standard | 0.01 | 1.36e-03 ± 2.6e-04 | 2.80e-02 | 0.186 ± 0.006 | 95.1% ± 1.0% | 9.26 |
| Identity | 0.01 | 4.58e-03 ± 1.3e-03 | 2.24e-02 | 0.208 ± 0.020 | 92.4% ± 1.3% | 7.62 |
| Standard | 0.02 | 3.04e-04 ± 5.4e-05 | 1.32e-02 | 0.265 ± 0.026 | 92.4% ± 1.8% | 9.61 |
| Identity | 0.02 | 1.31e-03 ± 4.1e-04 | 1.17e-02 | 0.270 ± 0.013 | 90.3% ± 1.3% | 8.61 |

![Experiment 4: test loss and accuracy versus depolarizing noise p, initial gradient variance versus p, and test loss curves at p = 0.02 and p = 0](results/exp04_hardware_noise.png)

*Figure 9. (a) Final test loss after 20 epochs vs. depolarizing noise p. (b) Final test accuracy vs. p (the axis starts at 85%). (c) Initial loss-gradient variance vs. p on a log scale, with mean values labelled above the error bars. (d) Test loss while training at p = 0.02 (solid) and without noise (dashed); shaded bands show ± std over 3 seeds for the p = 0.02 curves.*

### Findings

- **Noiseless control matches Experiment 2.** At p = 0, standard init ends at test loss 0.094 ± 0.012 / 97.2% and identity blocks at 0.147 ± 0.012 / 96.9%: identity blocks have 2.6× larger Init Var(g) but no accuracy gain.
- **Gate noise shrinks initial gradients in both arms.** From p = 0 to p = 0.02, Init Var(g) drops 21× for standard init (6.37e-03 → 3.04e-04) and 12.7× for identity blocks (1.66e-02 → 1.31e-03); mean |g| drops 4.6× and 3.8×. The identity/standard Var(g) ratio rises from 2.6× to 4.3×, while the d⟨Z₀⟩/dθ variance stays below standard init at every p (ratio 0.13 → 0.44).
- **Noise mostly shrinks the identity output instead of scrambling it.** Max |⟨Z₀⟩ − cos x₀| at initialization grows from 9.5e-07 at p = 0 to 0.24–0.29, 0.42–0.49 and 0.66–0.74 at p = 0.005, 0.01 and 0.02. A fit ⟨Z₀⟩ ≈ f·cos x₀ gives f = 0.72–0.76, 0.51–0.58 and 0.26–0.34, with RMS residuals of only 0.01–0.04, so the cos x₀ shape largely survives.† The identity initial test loss falls from 1.665 to 1.305, 1.062 and 0.814 as the output shrinks toward 0.
- **Both models degrade with p, similarly.** Standard: test loss 0.094 → 0.128 → 0.186 → 0.265, accuracy 97.2% → 96.9% → 95.1% → 92.4% (4.9 points lost). Identity: loss 0.147 → 0.164 → 0.208 → 0.270, accuracy 96.9% → 95.5% → 92.4% → 90.3% (6.6 points lost).
- **Identity blocks show no benefit with exact readout, at any p.** Their test loss is higher at p = 0, 0.005 and 0.01 (+0.053, +0.036, +0.022) and tied at p = 0.02 (+0.006, 0.270 vs. 0.265; seed std 0.013–0.026). Accuracy is 0.3 points lower at p = 0 (within one test point) and 1.4–2.8 points lower at p = 0.005–0.02. The 2.1-point gap at p = 0.02 comes from one seed; the other two score identically.
- **This does not test whether the Experiment 3 advantage survives gate noise.** That advantage appeared only with limited shots. This run uses exact gradients and exact readout, so there was no advantage at p = 0 to lose. Testing it needs gate noise and finite shots in the same run.
- **The identity circuit carries avoidable noise.** Its two middle CNOT rings cancel, but each of these 12 CNOTs still adds noise. Without them, the initial signal f at p = 0.02 is about 28% larger (0.39 vs. 0.30).† A compiler would normally remove them. The effect on trained accuracy is not measured.
- **The readout scale grows with noise.** Final a rises from 8.54 to 9.61 (standard) and 6.57 to 8.61 (identity) as the optimizer compensates for the noise-shrunken ⟨Z₀⟩; identity finishes at the smaller scale.
- **Takeaway.** At 6 qubits with exact readout and Adam, depolarizing gate noise reduces raw gradients and degrades both circuits, and identity blocks show no benefit. Experiment 5 combines gate noise with shot-limited training.

† From a separate one-off check of the initial circuits (seeds 42–44, first 64 training samples), not written by the script or stored in `results/`.

---

## Experiment 4b — Initialization vs. circuit structure

**Script:** `experiment_04b_circuit_controls.py` · **Metrics:** `results/exp04b_metrics.json`

### Setup

- **Arms:** `standard6` (6 `StronglyEntanglingLayers`, 108 parameters, 36 CNOTs), `standard3` (3 layers, 54 parameters, 18 CNOTs), `mirrored_identity` (3 layers + 3 inverse layers, θ_B = θ_A at init, 108 parameters, 24 CNOTs) and `mirrored_random` (same circuit, θ_A and θ_B drawn independently). The two middle CNOT rings of the mirrored circuit always cancel and are removed.
- **Training:** 6 qubits, same make_moons split, readout (a = 5, b = 0), Adam lr 0.05, batch 32 and 20 epochs as in Experiment 4, but 10 seeds (42–51). Gradients are exact. Limited shots apply only to reading out the test predictions; S-shot accuracy is the exact expected value (binomial sum).
- **Noise:** two-qubit depolarizing with p ∈ {0, 0.003, 0.01, 0.02} after every CNOT, single-qubit depolarizing with p/10 after every RY and Rot. This is milder than Experiment 4, which used the same p on every gate, so the two are only directly comparable at p = 0.
- **Statistics:** differences are paired by seed, with uncorrected 95% t intervals. A control repeats p = 0 and 0.02 with 60 epochs.
- **Simulator:** ⟨Z₀⟩ is evolved backwards in the Pauli basis, which matches PennyLane `default.mixed` to 1.8e-13 in values and gradients. It uses float64. In float32, 34 of the 108 initial gradients of the identity start are rounding noise (≤ 1e-7) instead of zero, and Adam amplifies them into real updates. At p = 0 this shifts the final test loss of single runs by up to ~0.01 (checked on seeds 42–44).

### Results (mean over 10 seeds, ± population std)

| Arm | CNOT noise p | Init Var(g) | Final test loss | Test acc, exact readout | Test acc, 128 shots | Test acc, 16 shots |
|---|---|---|---|---|---|---|
| Standard, 6 layers | 0 | 6.26e-03 | 0.100 ± 0.009 | 97.1% | 96.7% | 92.1% ± 0.6% |
| Standard, 3 layers | 0 | 3.51e-03 | 0.183 ± 0.034 | 94.5% | 93.2% | 84.7% ± 2.7% |
| Mirrored, identity start | 0 | 1.68e-02 | 0.136 ± 0.010 | 97.0% | 96.1% | 91.9% ± 0.9% |
| Mirrored, random start | 0 | 5.48e-03 | 0.106 ± 0.005 | 97.3% | 96.6% | 91.0% ± 0.8% |
| Standard, 6 layers | 0.003 | 4.86e-03 | 0.107 ± 0.009 | 97.1% | 96.5% | 91.0% ± 0.5% |
| Standard, 3 layers | 0.003 | 3.29e-03 | 0.186 ± 0.034 | 94.2% | 93.0% | 84.3% ± 2.7% |
| Mirrored, identity start | 0.003 | 1.43e-02 | 0.138 ± 0.009 | 96.9% | 96.0% | 91.4% ± 1.1% |
| Mirrored, random start | 0.003 | 4.68e-03 | 0.110 ± 0.007 | 97.2% | 96.5% | 90.2% ± 1.1% |
| Standard, 6 layers | 0.01 | 2.70e-03 | 0.131 ± 0.006 | 97.0% | 95.7% | 86.9% ± 0.7% |
| Standard, 3 layers | 0.01 | 2.84e-03 | 0.192 ± 0.033 | 94.3% | 92.6% | 83.6% ± 2.7% |
| Mirrored, identity start | 0.01 | 9.87e-03 | 0.153 ± 0.012 | 96.4% | 95.2% | 89.6% ± 1.4% |
| Mirrored, random start | 0.01 | 3.24e-03 | 0.123 ± 0.006 | 97.3% | 96.1% | 88.0% ± 0.8% |
| Standard, 6 layers | 0.02 | 1.18e-03 | 0.185 ± 0.009 | 95.6% | 93.6% | 80.3% ± 1.0% |
| Standard, 3 layers | 0.02 | 2.31e-03 | 0.201 ± 0.027 | 94.2% | 92.1% | 82.6% ± 2.5% |
| Mirrored, identity start | 0.02 | 5.96e-03 | 0.177 ± 0.013 | 94.8% | 94.2% | 86.7% ± 1.2% |
| Mirrored, random start | 0.02 | 1.93e-03 | 0.150 ± 0.006 | 96.5% | 94.9% | 84.8% ± 0.8% |

![Experiment 4b: test loss and 16-shot accuracy versus CNOT noise for four arms, and paired differences between the identity start and the other arms](results/exp04b_summary.png)

*Figure 10. (a) Final test loss after 20 epochs vs. CNOT noise. (b) Test accuracy with 16-shot readout (the axis does not start at 0). (c, d) Paired differences between the identity start and each other arm, with 95% intervals over 10 seeds.*

### Findings

- **Initialization alone has a small, mixed effect.** On the same mirrored circuit, the identity start ends at higher test loss than the random start at every p (+0.026 to +0.030, all intervals exclude 0) but reads out slightly better with 16 shots: +0.9 [−0.0, +1.8], +1.3 [−0.1, +2.7], +1.5 [+0.2, +2.8] and +1.9 [+0.8, +3.0] points at p = 0, 0.003, 0.01 and 0.02. With 128 shots or exact readout it is not better.
- **Most of the robustness to gate noise comes from the circuit, not the initialization.** At p = 0.02 with 16 shots, the identity start beats the 6-layer standard circuit by 6.4 points [+5.4, +7.4]. The randomly started mirrored circuit already gains 4.5 of them [+3.6, +5.5]; it has 24 CNOTs instead of 36.
- **At p = 0.003 there is no clear difference to the 6-layer circuit.** The identity start is +0.4 points [−0.7, +1.6] with 16 shots. The advantage appears at p = 0.01 (+2.6 [+1.3, +3.9]) and above.
- **Fewer gates are not automatically better.** The 3-layer circuit loses the least accuracy to noise (84.7% → 82.6% with 16 shots) but starts lowest and stays below the identity start at every p (by 4.1–7.2 points). It also has half the parameters, so gate count and capacity are not separated.
- **Longer training keeps the picture.** With 60 epochs the loss gap between identity and random start shrinks to +0.008 (p = 0) and +0.007 (p = 0.02), so most of it is slower training. The 16-shot gain stays: +1.1 [+0.2, +2.0] and +2.4 [+1.2, +3.7] points.
- **Takeaway.** When only the readout is shot-limited, the identity start is worth about 1–2 points of 16-shot accuracy; removing a third of the CNOTs is worth more once noise is high. This does not test shot-limited *training* under gate noise, where Experiment 3 found the large advantage. Experiment 5 does, at 6 qubits.

---

## Experiment 5 — Shot-limited training under gate noise

**Script:** `experiment_05_noisy_shot_training.py` · **Metrics:** `results/exp05_metrics.json`

### Setup

- **Arms:** the four of Experiment 4b plus `mirrored_small`, the same mirrored circuit with all angles set to 0.1× the base random draw (|angle| < 0.32). Its CNOTs cancel at zero angles, so it also starts near the identity. The three mirrored arms differ only in their starting angles.
- **Training:** 6 qubits, parameter-shift gradients from 16 or 128 shots per circuit (plus an exact control), depolarizing noise as in Experiment 4b (p per CNOT, p/10 per single-qubit gate), 20 seeds (42–61), 30 epochs, Adam lr 0.05, batch 32, readout a = 5, b = 0.
- **Main metric, fixed before the run:** test accuracy when predictions are read out with the training shots, at an equal total shot budget (7.5 million shots at 16 shots per circuit, 60 million at 128). That is epoch 15 for the 108-parameter arms and epoch 30 for `standard3`, which has half the parameters. Epoch 30 of all arms is a longer-training control.
- **Statistics:** differences are paired by seed, with 95% t intervals, uncorrected for multiple comparisons.

### Results (test accuracy at equal shot budget, mean ± population std over 20 seeds)

| Arm | Training and readout shots | p = 0 | p = 0.003 | p = 0.01 | p = 0.02 | Init SNR, p = 0 → 0.02 |
|---|---|---|---|---|---|---|
| Standard, 6 layers | 16 | 89.4% ± 0.6% | 87.7% ± 1.0% | 82.4% ± 1.4% | 74.5% ± 1.5% | 0.92 → 0.42 |
| Standard, 3 layers | 16 | 83.6% ± 2.7% | 83.3% ± 2.4% | 82.8% ± 2.2% | 81.6% ± 3.2% | 0.92 → 0.76 |
| Mirrored, identity start | 16 | 89.3% ± 1.2% | 88.0% ± 1.4% | 86.5% ± 1.2% | 83.7% ± 1.3% | 1.56 → 0.88 |
| Mirrored, small-angle start | 16 | 89.6% ± 1.3% | 88.6% ± 1.8% | 86.2% ± 1.3% | 83.1% ± 1.4% | 2.00 → 1.28 |
| Mirrored, random start | 16 | 89.1% ± 0.9% | 88.0% ± 1.2% | 85.7% ± 1.3% | 82.3% ± 1.9% | 0.98 → 0.60 |
| Standard, 6 layers | 128 | 96.4% ± 0.4% | 95.9% ± 0.5% | 94.4% ± 0.8% | 91.4% ± 0.9% | 2.74 → 1.27 |
| Standard, 3 layers | 128 | 92.2% ± 3.0% | 92.8% ± 2.3% | 91.2% ± 3.6% | 91.2% ± 2.7% | 2.71 → 2.27 |
| Mirrored, identity start | 128 | 94.4% ± 0.9% | 94.1% ± 0.9% | 92.9% ± 1.0% | 91.0% ± 1.1% | 4.43 → 2.51 |
| Mirrored, small-angle start | 128 | 95.4% ± 0.6% | 94.7% ± 1.0% | 93.9% ± 1.0% | 91.4% ± 1.4% | 5.70 → 3.66 |
| Mirrored, random start | 128 | 95.9% ± 0.7% | 95.4% ± 0.9% | 94.6% ± 0.6% | 93.1% ± 1.0% | 2.91 → 1.81 |

| Paired difference (points) | Shots | p = 0 | p = 0.003 | p = 0.01 | p = 0.02 |
|---|---|---|---|---|---|
| Start: identity − random | 16 | +0.1 [−0.5, +0.8] | +0.0 [−1.0, +1.1] | +0.7 [−0.2, +1.6] | +1.4 [+0.3, +2.5] |
| Start: identity − random | 128 | −1.5 [−2.0, −1.0] | −1.3 [−1.8, −0.8] | −1.7 [−2.2, −1.2] | −2.1 [−2.9, −1.3] |
| Start: small-angle − random | 16 | +0.5 [−0.3, +1.3] | +0.6 [−0.4, +1.6] | +0.5 [−0.5, +1.5] | +0.8 [−0.2, +1.8] |
| Start: small-angle − random | 128 | −0.5 [−0.9, −0.1] | −0.6 [−1.2, −0.0] | −0.7 [−1.3, −0.1] | −1.6 [−2.5, −0.8] |
| Circuit: mirrored − standard 6, random starts | 16 | −0.2 [−0.8, +0.3] | +0.3 [−0.4, +1.0] | +3.4 [+2.4, +4.3] | +7.8 [+6.6, +8.9] |
| Circuit: mirrored − standard 6, random starts | 128 | −0.5 [−1.0, −0.1] | −0.6 [−1.0, −0.1] | +0.2 [−0.3, +0.7] | +1.7 [+0.9, +2.4] |
| Both: identity − standard 6 | 16 | −0.1 [−0.9, +0.7] | +0.4 [−0.5, +1.2] | +4.1 [+3.2, +5.0] | +9.2 [+8.3, +10.1] |
| Both: identity − standard 6 | 128 | −2.1 [−2.5, −1.6] | −1.8 [−2.2, −1.5] | −1.5 [−2.1, −0.9] | −0.4 [−1.2, +0.4] |

![Experiment 5: accuracy after 16-shot and 128-shot training versus CNOT noise for five arms, accuracy versus shots spent, and the separate effects of start and circuit](results/exp05_summary.png)

*Figure 11. (a, b) Test accuracy after training and reading out with 16 or 128 shots (axes do not start at 0). (c) Accuracy vs. training shots spent at 2% CNOT noise. (d) Paired effects of the start and of the circuit with 16 shots, with 95% intervals over 20 seeds.*

### Findings

- **The circuit matters far more than the start.** At p = 0.02 with 16 shots, the mirrored circuit beats the 6-layer standard circuit by 7.8 points when both start randomly. The identity start adds 1.4 points on top. At p = 0.01 the numbers are 3.4 and 0.7, the latter with an interval that includes 0.
- **The start effect is small and mostly early speed.** At p = 0.02 with 16 shots, the identity start leads the random start by 2.9 points at epoch 5, 1.4 at epoch 15 and 0.8 [−0.3, +1.9] at epoch 30. At p ≤ 0.003 there is no clear effect at epoch 15 or 30.
- **With 128 shots, near-identity starts are worse.** At equal budget the identity start is 1.3–2.1 points below the random start at every p, and the small-angle start 0.5–1.6 points below. The gaps shrink to 0.4–1.0 and 0.2–0.6 points by epoch 30.
- **The small-angle start does about as well as the identity start.** With 16 shots no difference is clear at equal budget. With 128 shots it is 0.7–1.0 points better at p ≤ 0.01. The paired-block construction has no visible advantage over simply starting with small angles.
- **Initial SNR does not predict the final ranking.** The small-angle start has the highest initial SNR everywhere (2.00 vs. 0.98 for the random start at p = 0, 16 shots) without a matching accuracy gain, and at 128 shots the two arms with the highest SNR lose to the random start. This qualifies the Experiment 3 finding that initial SNR tracks the damage.
- **The Experiment 3 advantage does not appear at 6 qubits.** Without gate noise and with 16 shots, identity and standard 6 are tied (89.3% vs. 89.4%); at 10 qubits Experiment 3 found 86.7% vs. 66.4%. Standard init starts at SNR 0.92 here but 0.21 there, so 6 qubits may simply be too easy. This run therefore cannot say whether the 10-qubit advantage survives gate noise, nor whether it comes from the start or the circuit. Experiment 3b answers the second question: mostly the circuit.
- **Shot-limited training hurts the standard circuit most under noise.** At p = 0.02 with 16-shot readout, training with 16 shots instead of exact gradients costs `standard6` 5.6 points and the mirrored arms 2.2–2.7.
- **The 3-layer circuit is limited by capacity.** It barely reacts to noise with 16 shots (83.6% → 81.6%) but stays below the identity start at every p (by 2.1–5.6 points). Only 28 of its 54 parameters can influence ⟨Z₀⟩.
- **Takeaway.** At 6 qubits, use the circuit with fewer noisy CNOTs; the choice of start is worth at most 1–2 points, only with very few shots and high noise, and costs accuracy at 128 shots.

### Method notes

- `PauliSimulator.shifted_values` computes all 2P shifted expectation values from one backward and one forward pass; shots are exact binomial draws. Values match `default.mixed` and gradients match autograd to 6.1e-13. The exact arms reproduce the Experiment 4b test losses at epoch 20 to 4.9e-07.
- The sweep has 1,200 runs and takes about 12 minutes with 8 workers, above the 5-minute target. `--validate-only` runs the checks and times single runs without writing results.

---

## Method notes and reproducibility

- **Seeds.** Data split seed 42 in all experiments. Experiment 1: 8 initialization draws for gradient statistics (seed 42 + 100·n), one training run per model. Experiments 2, 3 and 4: seeds 42, 43, 44; each seed is one initialization and one training run. The paired init draw uses a generator seeded with `seed + 1000·n_qubits`, and standard and identity use the same base draw. Experiment 4 trains for 20 epochs and evaluates test metrics at epochs 1, 5, 10, 15 and 20.
- **Parallelism.** Experiments 2–4 run independent jobs in worker processes; exp02 uses `min(6, cpu_count)` workers with 1 thread each, exp03 uses 5 workers × 2 threads to fill the 10-core M4, and exp04 uses `min(10, cpu_count)` = 10 workers with 1 thread each, submitting the noisiest jobs first. Every job has its own seed and noise stream, so results do not depend on scheduling order; exp02 was checked bit-for-bit against a serial rerun.
- **Metrics files.** `expNN_metrics.json` stores the full configuration, aggregate mean/std over seeds, and per-run histories (including readout parameters a and b in Experiments 2–4, the simulator validation report in Experiments 3–4, and the identity self-check deviations in Experiment 4). CSVs hold tidy per-run tables for plotting or reanalysis.
- **Figures.** All figures are written headless (`Agg`), white background, 150 dpi PNG, with panel titles that state the metric, the number of seeds and the error-bar meaning.

---

## Limitations and next steps

### Limitations

- **Small, easy datasets.** Everything except Experiment 3f uses `make_moons` (240 samples, 2 features, noise 0.15, one split, seed 42). Experiment 3f adds circles, breast cancer and digits 3 vs. 8, also with 240 samples and one split each, and tests only the circuit comparison without gate noise. Test accuracy moves in steps of 1/96 ≈ 1.0 percentage point, so small accuracy gaps (e.g. 97.2% vs. 97.6%) are one test sample.
- **Few seeds.** Experiment 1 trains one seed per model (gradient statistics over 8 inits); Experiments 2, 3 and 4 use 3 seeds and report population std. No significance tests were run. Experiment 3 covers a single circuit size (10 qubits); Experiment 4 covers a single circuit size (6 qubits). Experiment 4b uses 10 seeds and reports paired 95% intervals without correction for multiple comparisons, also at 6 qubits only; Experiment 5 does the same with 20 seeds.
- **One ansatz family and depth.** All circuits use `AngleEmbedding(RY)` with tiled features and `StronglyEntanglingLayers` at depth 6; results may differ for other entangling structures, depths or encodings.
- **Initialization and circuit structure are mixed.** In Experiments 2–4 the identity circuit has two CNOT rings that always cancel, so it has a third fewer effective CNOTs than the standard circuit. Experiment 4b adds the missing control (the same 3+3 circuit with independently drawn halves), but only at 6 qubits and with exact training. Experiment 5 repeats it with shot-limited training, still at 6 qubits, where the Experiment 3 advantage does not appear. Experiment 3b adds the matching 10-qubit control: there, too, most of the advantage comes from the circuit. Experiment 3c compares six circuits at 10 qubits and explains only part of the effect; Experiment 3d extends the comparison to 6–12 qubits and 4–8 layers. Experiment 2 (exact training, 4–12 qubits) has no such control.
- **The readout start inflates part of the identity-block advantage.** With a = 5 and b = 0, the identity circuit's initial output cos(x₀) gives saturated logits and a high initial loss (1.762). The output-gradient variance gap at 12 qubits is 11.5×, versus the 152× gap in loss-gradient variance. How much of the finite-shot robustness survives with a = 1 or a frozen scale is not yet tested.
- **Idealized noise models.** Experiment 3's shots are exact binomial draws from exact expectation values. Experiment 4 adds depolarizing gate noise only: there are no readout flips, no amplitude damping or drift, and no finite shots, and the inverse block gets the same noise as the forward block. It tests four noise levels (p = 0–0.02) on 6 qubits for 20 epochs; higher noise levels and other noise channels are untested. Native hardware could behave differently.
- **Exact simulation and Adam mask small gradients.** var(g) is tiny at 12 qubits for standard init, yet Adam still trains; the experiments show where raw gradient scale matters (few-shot training), not whether the same holds for other optimizers.
- **Pinned older stack.** The environment is pinned to Python 3.9, PennyLane 0.38.0 and autoray 0.7.2 (macOS arm64, CPU-only). Other platforms or newer versions are untested.

### Next steps

*Experiments 3b, 3c, 3d, 3e and 3f (circuit controls) and 4, 4b and 5 (gate noise) are now implemented; the three scripts named below are still planned and not yet implemented.*

**1. Data re-uploading.** In the current circuit the two features are encoded once, followed by a fixed variational block. Data re-uploading interleaves encoding and variational layers, `[AngleEmbedding(x) → variational block] × L`, which raises the Fourier degree of the model and makes it more expressive. Planned experiment (`experiment_06_data_reuploading.py`): 4 / 8 / 10 / 12 qubits, L = 2 and 3, standard vs. identity-block blocks (each variational block initialized as 3 layers + 3 adjoint layers), readout a = 5 and a = 1, exact and 16 / 128 / 1024-shot training. Questions: does re-uploading change the gradient scaling, does the identity-block SNR advantage survive, and does extra expressivity hurt finite-shot robustness? It requires extending `ShiftSimulator` so the schedule can interleave embedding layers and their shifted copies.

**2. Quantum phase classification.** Replace the toy two-moons task with a physics problem: classify the ground-state phase of the 1D transverse-field Ising model H = −J Σ ZᵢZᵢ₊₁ − h Σ Xᵢ across the critical point h/J = 1 (ferromagnetic for h < J, paramagnetic for h > J). Ground states come from exact diagonalization for 6–10 qubits; per-sample features such as ⟨Z₀Z₁⟩, ⟨Z₀Z₂⟩ and ⟨X₀⟩ feed the same angle-encoding VQC. Planned experiment (`experiment_07_quantum_phase_classification.py`): 8 qubits, standard vs. identity-block init, 3 seeds, exact and finite-shot training with exact vs. finite-shot readout, and error analysis near the critical point. Questions: does the Experiment 3 identity-block advantage survive on quantum-state inputs, and can a small VQC locate the phase boundary with few shots?

**3. Scaling past 20+ qubits on a 64 GB desktop PC.** Statevector memory is 2ⁿ complex amplitudes: 8.4 MB at 20 qubits, 134 MB at 24, 2.1 GB at 28, 8.6 GB at 30 and 34 GB at 32 with complex64 (double with complex128) for a single state. Backprop multiplies that by batch size and depth, so the MacBook Air stays capped at ≤ 14 qubits. Planned desktop-only experiment (`experiment_08_qubit_scaling.py`): switch to the C++/OpenMP `lightning.qubit` backend (PennyLane-Lightning) or a GPU backend if present, use complex64, use adjoint differentiation for constant memory in depth, keep batches small, add a memory guard and log peak RAM and wall time at 16, 18, 20, 22, 24 and 26 qubits for standard vs. identity init. Above ~28–30 qubits, exact simulation stops being practical even on 64 GB, so the next step is tensor-network/MPS simulation for low-entanglement circuits or real hardware.

**Smaller follow-ups:** train the stuck circuits of Experiments 3c–3f longer than 15 epochs, and repeat the 12-qubit part of Experiment 3e with more seeds; Experiment 3f at 12 qubits and with several data splits, and the gate-noise experiments on its datasets; plain SGD or gradient clipping without Adam rescaling; frozen or unit readout scale; combined gate + readout noise with 16 / 128 shots (extending Experiment 4); factor shared data, circuit and simulator code into `qml_common.py`.

---

## Research log

`CLAUDE.md` is the working research log. It records hardware rules for local runs, environment notes, conventions, full findings for Experiments 1–5, and the detailed roadmap for the next experiments. Raw per-run numbers live in `results/*.json` and `results/*.csv`.
