# Barren Plateaus, Identity-Block Initialization, and Noise

**A four-experiment study of trainability in variational quantum classifiers**

This repository contains four self-contained experiments that trace a single question from start to finish: *when does a variational quantum classifier stop learning, and what actually fixes it?* Using a small two-moons benchmark and CPU simulation, we first reproduce the barren plateau on a shallow hardware-efficient ansatz (Experiment 1), then remove a hidden loss floor caused by an unscaled readout and test Identity-Block Initialization (Experiment 2), switch from exact expectation values to finite measurement shots, where Identity-Block Initialization shows a clear advantage (Experiment 3), and finally add physical depolarizing gate noise with a density-matrix simulator (Experiment 4), where both models degrade and identity blocks show no benefit with exact readout. Whether the finite-shot advantage survives gate noise is still open. Every number, figure and log in this README comes from the scripts in this repository and is reproduced by them, except for one check of the initial circuits that is marked in Experiment 4.

**Keywords:** variational quantum classifier, barren plateau, identity-block initialization, finite-shot noise, depolarizing gate noise, density-matrix simulation, parameter-shift rule, PennyLane, PyTorch.

---

## Key results at a glance

| # | Question | Headline result |
|---|---|---|
| **1** | How fast do gradients vanish as qubits grow? | Initial gradient variance Var(g) falls **522× (≈520×)** from 4 to 12 qubits (8.41e-04 → 1.61e-06, about 2× the 2^-(n+1) 2-design prediction). The unscaled ⟨Z₀⟩ readout also caps `BCEWithLogitsLoss` at a minimum of ln(1 + e⁻¹) = **0.313**; all VQC runs level off at 0.436–0.499 test loss (87.5–88.5% accuracy), while a classical MLP reaches 0.043 (97.9%). |
| **2** | Is the bad training caused by the plateau or the readout? Does Identity-Block Initialization help? | A trainable scaled readout `logit = a⟨Z₀⟩ + b` removes the floor: at 12 qubits test loss drops to **0.079–0.096** and accuracy rises to **97.2–97.6%**. Identity blocks stop the exponential gradient decay at initialization (Var(g) drops 4.7× vs. 384× for standard init; **152×** larger at 12 qubits), but with exact simulation and Adam they give **no final improvement** over standard init (slightly worse at 4 qubits). |
| **3** | When do identity blocks pay off? | Under **16 finite shots** per circuit, Identity-Block Initialization keeps **86.7%** test accuracy when predictions are read out with 16 shots, while standard initialization collapses to **66.4%** (test loss 0.282 vs. 0.542). Exact readout hides this failure (87.5% vs. 92.0%). The initial gradient signal-to-noise ratio is ~6× higher for identity blocks at every shot count. |
| **4** | How does physical gate noise affect both models? | **Gate noise hurts both models, and identity blocks show no benefit with exact readout.** On a 6-qubit density-matrix simulator, raising depolarizing gate noise p from 0 to 0.02 cuts Init Var(g) by **21×** (standard) and **12.7×** (identity). Final accuracy falls from 97.2% to **92.4%** (standard) and 96.9% to **90.3%** (identity). This run has no shot limit, so it does not test whether the Experiment 3 advantage survives gate noise. |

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
├── experiment_04_hardware_noise.py       # depolarizing gate noise on default.mixed (density matrix)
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
    ├── exp04_hardware_noise.png          # Exp 4 figure
    ├── exp04_metrics.json                # Exp 4 full metrics
    ├── exp04_epoch_log.csv               # Exp 4 per-epoch logs
    └── exp04_init_gradients.csv          # Exp 4 initial gradient statistics
```

All scripts are standalone: each fixes its seeds, rebuilds the same `make_moons` split (240 samples, noise 0.15, 144 train / 96 test, split seed 42), creates `results/` if needed, trains on CPU with PyTorch, writes its four outputs to `results/`, and prints a summary table. The `results/` directory is tracked so figures and metrics can be inspected without rerunning the experiments.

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

# Run each experiment (about 1.5, 4.5, 5.3 and 24 minutes respectively on the machine above)
python experiment_01_barren_plateau.py
python experiment_02_identity_blocks.py
python experiment_03_shot_noise.py
python experiment_04_hardware_noise.py
```

If you already have the repository folder, skip the `git clone` line. Without activating the virtual environment, run the scripts directly with `.venv/bin/python experiment_NN_<topic>.py`.

| Script | Outputs in `results/` | Runtime (M4, 10 cores) |
|---|---|---|
| `experiment_01_barren_plateau.py` | `exp01_summary.png`, `exp01_metrics.json`, `exp01_epoch_log.csv`, `exp01_init_gradients.csv` | ~87 s |
| `experiment_02_identity_blocks.py` | `exp02_identity_blocks.png`, `exp02_metrics.json`, `exp02_epoch_log.csv`, `exp02_init_gradients.csv` | ~271 s |
| `experiment_03_shot_noise.py` | `exp03_shot_noise.png`, `exp03_metrics.json`, `exp03_epoch_log.csv`, `exp03_init_gradients.csv` | ~316 s |
| `experiment_04_hardware_noise.py` | `exp04_hardware_noise.png`, `exp04_metrics.json`, `exp04_epoch_log.csv`, `exp04_init_gradients.csv` | ~1440 s (24 min) |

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
- **Caveat: circuit structure is not controlled.** As in Experiment 2, two CNOT rings of the identity circuit always cancel (40 effective CNOTs vs. 60 for standard at 10 qubits), so the advantage cannot yet be attributed to initialization alone.
- **Takeaway.** Identity-Block Initialization pays off when shots are scarce (128 or fewer here), not with an exact simulator or 1,024 shots. It reduces shot-noise damage but does not remove it. As in Experiment 2, part of the larger initial gradient comes from the high initial loss of the identity start, not only from avoiding the plateau.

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

*Figure 4. (a) Final test loss after 20 epochs vs. depolarizing noise p. (b) Final test accuracy vs. p (the axis starts at 85%). (c) Initial loss-gradient variance vs. p on a log scale, with mean values labelled above the error bars. (d) Test loss while training at p = 0.02 (solid) and without noise (dashed); shaded bands show ± std over 3 seeds for the p = 0.02 curves.*

### Findings

- **Noiseless control matches Experiment 2.** At p = 0, standard init ends at test loss 0.094 ± 0.012 / 97.2% and identity blocks at 0.147 ± 0.012 / 96.9%: identity blocks have 2.6× larger Init Var(g) but no accuracy gain.
- **Gate noise shrinks initial gradients in both arms.** From p = 0 to p = 0.02, Init Var(g) drops 21× for standard init (6.37e-03 → 3.04e-04) and 12.7× for identity blocks (1.66e-02 → 1.31e-03); mean |g| drops 4.6× and 3.8×. The identity/standard Var(g) ratio rises from 2.6× to 4.3×, while the d⟨Z₀⟩/dθ variance stays below standard init at every p (ratio 0.13 → 0.44).
- **Noise mostly shrinks the identity output instead of scrambling it.** Max |⟨Z₀⟩ − cos x₀| at initialization grows from 9.5e-07 at p = 0 to 0.24–0.29, 0.42–0.49 and 0.66–0.74 at p = 0.005, 0.01 and 0.02. A fit ⟨Z₀⟩ ≈ f·cos x₀ gives f = 0.72–0.76, 0.51–0.58 and 0.26–0.34, with RMS residuals of only 0.01–0.04, so the cos x₀ shape largely survives.† The identity initial test loss falls from 1.665 to 1.305, 1.062 and 0.814 as the output shrinks toward 0.
- **Both models degrade with p, similarly.** Standard: test loss 0.094 → 0.128 → 0.186 → 0.265, accuracy 97.2% → 96.9% → 95.1% → 92.4% (4.9 points lost). Identity: loss 0.147 → 0.164 → 0.208 → 0.270, accuracy 96.9% → 95.5% → 92.4% → 90.3% (6.6 points lost).
- **Identity blocks show no benefit with exact readout, at any p.** Their test loss is higher at p = 0, 0.005 and 0.01 (+0.053, +0.036, +0.022) and tied at p = 0.02 (+0.006, 0.270 vs. 0.265; seed std 0.013–0.026). Accuracy is 0.3 points lower at p = 0 (within one test point) and 1.4–2.8 points lower at p = 0.005–0.02. The 2.1-point gap at p = 0.02 comes from one seed; the other two score identically.
- **This does not test whether the Experiment 3 advantage survives gate noise.** That advantage appeared only with limited shots. This run uses exact gradients and exact readout, so there was no advantage at p = 0 to lose. Testing it needs gate noise and finite shots in the same run.
- **The identity circuit carries avoidable noise.** Its two middle CNOT rings cancel, but each of these 12 CNOTs still adds noise. Without them, the initial signal f at p = 0.02 is about 28% larger (0.39 vs. 0.30).† A compiler would normally remove them. The effect on trained accuracy is not measured.
- **The readout scale grows with noise.** Final a rises from 8.54 to 9.61 (standard) and 6.57 to 8.61 (identity) as the optimizer compensates for the noise-shrunken ⟨Z₀⟩; identity finishes at the smaller scale.
- **Takeaway.** At 6 qubits with exact readout and Adam, depolarizing gate noise reduces raw gradients and degrades both circuits, and identity blocks show no benefit. Whether their finite-shot advantage survives gate noise is still open.

† From a separate one-off check of the initial circuits (seeds 42–44, first 64 training samples), not written by the script or stored in `results/`.

---

## Method notes and reproducibility

- **Seeds.** Data split seed 42 in all experiments. Experiment 1: 8 initialization draws for gradient statistics (seed 42 + 100·n), one training run per model. Experiments 2, 3 and 4: seeds 42, 43, 44; each seed is one initialization and one training run. The paired init draw uses a generator seeded with `seed + 1000·n_qubits`, and standard and identity use the same base draw. Experiment 4 trains for 20 epochs and evaluates test metrics at epochs 1, 5, 10, 15 and 20.
- **Parallelism.** Experiments 2–4 run independent jobs in worker processes; exp02 uses `min(6, cpu_count)` workers with 1 thread each, exp03 uses 5 workers × 2 threads to fill the 10-core M4, and exp04 uses `min(10, cpu_count)` = 10 workers with 1 thread each, submitting the noisiest jobs first. Every job has its own seed and noise stream, so results do not depend on scheduling order; exp02 was checked bit-for-bit against a serial rerun.
- **Metrics files.** `expNN_metrics.json` stores the full configuration, aggregate mean/std over seeds, and per-run histories (including readout parameters a and b in Experiments 2–4, the simulator validation report in Experiments 3–4, and the identity self-check deviations in Experiment 4). CSVs hold tidy per-run tables for plotting or reanalysis.
- **Figures.** All figures are written headless (`Agg`), white background, 150 dpi PNG, with panel titles that state the metric, the number of seeds and the error-bar meaning.

---

## Limitations and next steps

### Limitations

- **One small toy dataset.** Everything uses `make_moons` (240 samples, 2 features, noise 0.15, one split, seed 42). Test accuracy moves in steps of 1/96 ≈ 1.0 percentage point, so small accuracy gaps (e.g. 97.2% vs. 97.6%) are one test sample.
- **Few seeds.** Experiment 1 trains one seed per model (gradient statistics over 8 inits); Experiments 2, 3 and 4 use 3 seeds and report population std. No significance tests were run. Experiment 3 covers a single circuit size (10 qubits); Experiment 4 covers a single circuit size (6 qubits).
- **One ansatz family and depth.** All circuits use `AngleEmbedding(RY)` with tiled features and `StronglyEntanglingLayers` at depth 6; results may differ for other entangling structures, depths or encodings.
- **Initialization and circuit structure are mixed.** In Experiments 2–4 the identity circuit has two CNOT rings that always cancel, so it has a third fewer effective CNOTs than the standard circuit. The missing control is the same 3+3 circuit with independently drawn halves.
- **The readout start inflates part of the identity-block advantage.** With a = 5 and b = 0, the identity circuit's initial output cos(x₀) gives saturated logits and a high initial loss (1.762). The output-gradient variance gap at 12 qubits is 11.5×, versus the 152× gap in loss-gradient variance. How much of the finite-shot robustness survives with a = 1 or a frozen scale is not yet tested.
- **Idealized noise models.** Experiment 3's shots are exact binomial draws from exact expectation values. Experiment 4 adds depolarizing gate noise only: there are no readout flips, no amplitude damping or drift, and no finite shots, and the inverse block gets the same noise as the forward block. It tests four noise levels (p = 0–0.02) on 6 qubits for 20 epochs; higher noise levels and other noise channels are untested. Native hardware could behave differently.
- **Exact simulation and Adam mask small gradients.** var(g) is tiny at 12 qubits for standard init, yet Adam still trains; the experiments show where raw gradient scale matters (few-shot training), not whether the same holds for other optimizers.
- **Pinned older stack.** The environment is pinned to Python 3.9, PennyLane 0.38.0 and autoray 0.7.2 (macOS arm64, CPU-only). Other platforms or newer versions are untested.

### Next steps

*Experiment 4 (gate noise) is now implemented; the three scripts named below are still planned and not yet implemented.*

**1. Data re-uploading.** In the current circuit the two features are encoded once, followed by a fixed variational block. Data re-uploading interleaves encoding and variational layers, `[AngleEmbedding(x) → variational block] × L`, which raises the Fourier degree of the model and makes it more expressive. Planned experiment (`experiment_05_data_reuploading.py`): 4 / 8 / 10 / 12 qubits, L = 2 and 3, standard vs. identity-block blocks (each variational block initialized as 3 layers + 3 adjoint layers), readout a = 5 and a = 1, exact and 16 / 128 / 1024-shot training. Questions: does re-uploading change the gradient scaling, does the identity-block SNR advantage survive, and does extra expressivity hurt finite-shot robustness? It requires extending `ShiftSimulator` so the schedule can interleave embedding layers and their shifted copies.

**2. Quantum phase classification.** Replace the toy two-moons task with a physics problem: classify the ground-state phase of the 1D transverse-field Ising model H = −J Σ ZᵢZᵢ₊₁ − h Σ Xᵢ across the critical point h/J = 1 (ferromagnetic for h < J, paramagnetic for h > J). Ground states come from exact diagonalization for 6–10 qubits; per-sample features such as ⟨Z₀Z₁⟩, ⟨Z₀Z₂⟩ and ⟨X₀⟩ feed the same angle-encoding VQC. Planned experiment (`experiment_06_quantum_phase_classification.py`): 8 qubits, standard vs. identity-block init, 3 seeds, exact and finite-shot training with exact vs. finite-shot readout, and error analysis near the critical point. Questions: does the Experiment 3 identity-block advantage survive on quantum-state inputs, and can a small VQC locate the phase boundary with few shots?

**3. Scaling past 20+ qubits on a 64 GB desktop PC.** Statevector memory is 2ⁿ complex amplitudes: 8.4 MB at 20 qubits, 134 MB at 24, 2.1 GB at 28, 8.6 GB at 30 and 34 GB at 32 with complex64 (double with complex128) for a single state. Backprop multiplies that by batch size and depth, so the MacBook Air stays capped at ≤ 14 qubits. Planned desktop-only experiment (`experiment_07_qubit_scaling.py`): switch to the C++/OpenMP `lightning.qubit` backend (PennyLane-Lightning) or a GPU backend if present, use complex64, use adjoint differentiation for constant memory in depth, keep batches small, add a memory guard and log peak RAM and wall time at 16, 18, 20, 22, 24 and 26 qubits for standard vs. identity init. Above ~28–30 qubits, exact simulation stops being practical even on 64 GB, so the next step is tensor-network/MPS simulation for low-entanglement circuits or real hardware.

**Smaller follow-ups:** more seeds (≥ 10) and datasets; plain SGD or gradient clipping without Adam rescaling; frozen or unit readout scale; combined gate + readout noise with 16 / 128 shots (extending Experiment 4); factor shared data, circuit and simulator code into `qml_common.py`.

---

## Research log

`CLAUDE.md` is the working research log. It records hardware rules for local runs, environment notes, conventions, full findings for Experiments 1–4, and the detailed roadmap for the next experiments. Raw per-run numbers live in `results/*.json` and `results/*.csv`.
