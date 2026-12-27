# CLAUDE.md

Project guidance for AI coding agents and humans working in this repository.

## Hardware rules

Development runs on a **MacBook Air M4 (16 GB RAM, 256 GB SSD)**. Treat these as hard rules:

- **Keep local experiments at ≤ 14 qubits.** A statevector needs 2^n complex amplitudes, so 14 qubits is already 16,384 amplitudes per circuit evaluation. Do not run 15+ qubit simulations locally.
- **Save plots cleanly to `results/`.** Use the non-interactive `Agg` backend, never `plt.show()`, use `constrained_layout`, a white background, 150 dpi PNG, and a descriptive name (`expNN_summary.png`).
- **Avoid large datasets.** Use small benchmarks (a few hundred to ~1,000 samples, e.g. `make_moons`) and mini-batches. Do not download or generate large datasets for local runs.
- Keep each experiment short (target: under ~5 minutes) and log metrics so runs do not need to be repeated.
- Keep memory use low: `float32` PyTorch tensors, batched circuit evaluation, and `torch.no_grad()` for evaluation.
- Do not commit `.venv/` or large binary artifacts.

## Environment

- Always use the project virtual environment: `.venv/bin/python experiment_NN_*.py`.
- Python 3.9 (arm64), PennyLane 0.38.0 (`default.qubit`), PyTorch 2.8.0, scikit-learn 1.6.1, matplotlib 3.9.4, NumPy 1.26.4.
- `requirements.txt` holds the pinned versions. `autoray==0.7.2` is pinned because PennyLane 0.38.0 imports `autoray.autoray.NumpyMimic`, which autoray 0.8 removed. Do not upgrade autoray without also upgrading PennyLane.
- CPU-only stack: `default.qubit` simulator with the PyTorch interface and `diff_method="backprop"`.

## Experiment conventions

- Experiment scripts live in the repo root and are named `experiment_NN_<topic>.py`.
- Each script is standalone and reproducible: fixed seeds, fixed data split, creates `results/` if it is missing.
- Every script writes its outputs to `results/`:
  - `expNN_summary.png` for the main figure (150 dpi),
  - `expNN_metrics.json` for the full summary,
  - `expNN_epoch_log.csv` and `expNN_init_gradients.csv` for raw logs.
- Print a concise summary table to the terminal at the end of a run.
- Log both accuracy and optimization diagnostics (loss, gradient mean and variance) so barren-plateau effects are visible.

## Repository & docs

- `README.md` is the public overview: the three-experiment story, figures, exact reproduction commands, and limitations.
- `.gitignore` excludes `.venv/`, `__pycache__/`, `.DS_Store`, `.freebuff/` and temp/scratch files. All scripts, `CLAUDE.md`, `README.md` and the full `results/` directory (PNG/JSON/CSV) are tracked so figures and logs can be checked without rerunning.
- Do not hand-edit files in `results/`; rerun the matching script so logs and figures stay consistent.

## Current experiments

- `experiment_01_barren_plateau.py` — VQC (4/8/12 qubits, depth 6) vs. a small classical MLP on `make_moons`; logs accuracy over 40 epochs and initial gradient statistics.
- `experiment_02_identity_blocks.py` — standard vs. identity-block initialization (4/8/12 qubits, depth 6, 3 seeds each) with trainable readout `logit = a⟨Z₀⟩ + b`; logs Init Var(g), final test loss and test accuracy.
- `experiment_03_shot_noise.py` — standard vs. identity-block initialization under finite-shot parameter-shift training (10 qubits, shots 1024/128/16 + exact control, 3 seeds each); logs init gradient SNR, final test loss, and test accuracy with exact and finite-shot readout.

## Findings & Research Log

### Experiment 1: barren plateau sweep (2026-12-27)

Setup: `AngleEmbedding(RY)` with the 2 features tiled over n qubits, `StronglyEntanglingLayers` at depth 6, ⟨Z₀⟩ used directly as the logit, weights uniform in [-π, π]. Var(g) is averaged over 8 initializations; training is one seed per model.

| Model | Params | Init Var(g) | Final test loss | Test acc |
|---|---|---|---|---|
| VQC, 4 qubits | 72 | 8.41e-04 | 0.436 | 87.5% |
| VQC, 8 qubits | 144 | 3.83e-05 | 0.451 | 87.5% |
| VQC, 12 qubits | 216 | 1.61e-06 | 0.499 | 88.5% |
| MLP | 193 | 1.26e-04 | 0.043 | 97.9% |

Findings:

- **Gradients vanish exponentially.** Var(g) falls 522x from 4 to 12 qubits, or 2^(-1.13n). The 2-design prediction for a single ⟨Z₀⟩ gradient is 2^-(n+1), a 256x drop; mid-circuit layers match it. The extra ~2x comes from more zero-gradient parameters and stronger cancellation when averaging over the data.
- **The unscaled readout caps the loss and is the binding constraint.** Since |⟨Z₀⟩| ≤ 1, `BCEWithLogitsLoss` cannot go below ln(1 + e⁻¹) = 0.313; VQC losses level off above it (0.436–0.499), and Experiment 2 shows that removing the bound drops the loss to 0.079–0.125. The MLP logit is unbounded, so the final losses are not a fair comparison.
- **Some parameters are dead.** Last-layer gates that ⟨Z₀⟩ cannot see carry no gradient signal (zero to numerical precision): 8/72, 31/144 and 73/216 parameters at 4, 8 and 12 qubits.
- **The VQC accuracies are indistinguishable.** 87.5% and 88.5% differ by one of 96 test points. Logistic regression gets 83.3%.
- The simulator is exact and Adam rescales small gradients, so the 12-qubit model still trains. With finite shots, gradients of ~1e-3 would need roughly 10^6 shots each to resolve.

### Experiment 2: identity blocks + trainable scaled readout (2026-12-27)

Setup: same make_moons split and training as Experiment 1 (40 epochs, batch 32, Adam lr 0.05), but every model uses a trainable readout `logit = a⟨Z₀⟩ + b` initialized at a = 5.0, b = 0.0. Three seeds (42, 43, 44) per configuration; each seed is one initialization and one 40-epoch run. `standard` is depth-6 `StronglyEntanglingLayers` with weights uniform in [-π, π]. `identity` is 3 layers followed by the adjoint of a second 3-layer block with separate parameters that start equal, so the 6-layer circuit is the identity at initialization; both have 18n quantum parameters. Init Var(g) is the variance of dLoss/dθ over the quantum parameters at initialization (a, b excluded), measured on the full training set. Values are means over 3 seeds; standard deviations are in `results/exp02_metrics.json`.

| Init | Qubits | Init Var(g) | Final test loss | Test acc |
|---|---|---|---|---|
| Standard | 4 | 1.75e-02 | 0.096 | 97.2% |
| Identity | 4 | 3.27e-02 | 0.125 | 95.8% |
| Standard | 8 | 1.06e-03 | 0.099 | 97.6% |
| Identity | 8 | 1.43e-02 | 0.103 | 96.9% |
| Standard | 12 | 4.54e-05 | 0.079 | 97.2% |
| Identity | 12 | 6.90e-03 | 0.096 | 97.6% |

Findings:

- **Identity blocks stop the exponential decay at initialization.** Init Var(g) drops 384x from 4 to 12 qubits for standard init but only 4.7x for identity blocks; at 12 qubits identity blocks keep 152x larger Var(g). Sanity check: all 9 identity runs start from the exact identity (θ_B = θ_A; the script asserts max |⟨Z₀⟩ − cos x₀| < 1e-5 before training and logs the measured value, 1.5e-6) and have the same init loss, 1.762.
- **They do not improve final performance.** At 12 qubits, identity blocks end at test loss 0.096 vs. 0.079 for standard init and test accuracy 97.6% vs. 97.2% (the gap is below one of 96 test points). Identity blocks are slightly worse at 4 qubits (loss 0.125 vs. 0.096) and equal at 8. With Adam and 40 epochs, standard init trains just as well.
- **The scaled readout removes the loss floor.** All six VQC configurations end at mean test loss 0.079–0.125 (per-seed range 0.068–0.140), well below the Experiment 1 floor of 0.313 (vs. 0.44–0.50 in Experiment 1), and 12-qubit test accuracy rises from 88.5% to 97.2–97.6%, near the Experiment 1 MLP (97.9%). The learned scale a ends at ~10.6–11.8 (standard) and ~8.1–8.4 (identity).
- **Part of the Var(g) gap is readout saturation, not the plateau.** A secondary diagnostic, the variance of d⟨Z₀⟩/dθ at initialization (logged in `exp02_init_gradients.csv` and `exp02_metrics.json`), drops 558x for standard init (6.27e-03 → 1.12e-05) but only 8.8x for identity blocks (1.14e-03 → 1.29e-04); the 12-qubit gap is 11.5x, not 152x. The readout a = 5 and the high initial loss (1.762, from saturated logits 5cos x₀) amplify identity-block loss gradients at initialization.
- **Takeaway:** at 12 qubits with a trainable scaled readout and Adam, identity-block initialization fixes vanishing gradients at initialization but does not improve final loss or accuracy. To look for a payoff, test settings where gradients are used at their raw scale (finite shots, plain SGD, or larger n).

### Experiment 3: finite-shot noise vs. initialization (2026-12-27)

Setup: 10 qubits, depth 6, shots 1024 / 128 / 16 plus an exact control (PennyLane backprop), 3 seeds (42, 43, 44), 15 epochs, batch 32, Adam lr 0.05. Data split, the init recipe per seed and readout `logit = a⟨Z₀⟩ + b` (a = 5, b = 0) match Experiment 2; circuits have 10 qubits. Finite-shot runs use the parameter-shift rule, with independent shots for every circuit. Test loss always uses exact readout. Init SNR is the RMS exact minibatch gradient divided by the RMS shot noise on it, over the parameters that can influence ⟨Z₀⟩ (133 of 180 for standard, 151 of 180 for identity). Values are means over 3 seeds, ± population std.

| Init | Training shots | Init SNR | Final test loss | Acc, exact readout | Acc, readout with training shots | Acc, 16-shot readout |
|---|---|---|---|---|---|---|
| Standard | exact | ∞ | 0.196 ± 0.044 | 96.5% | 96.5% | 81.3% |
| Identity | exact | ∞ | 0.187 ± 0.027 | 93.4% | 93.4% | 90.1% |
| Standard | 1024 | 1.82 | 0.232 ± 0.046 | 95.8% | 95.9% | 76.5% |
| Identity | 1024 | 10.31 | 0.209 ± 0.018 | 92.7% | 92.9% | 88.7% |
| Standard | 128 | 0.63 | 0.337 ± 0.008 | 93.8% | 87.4% | 68.9% |
| Identity | 128 | 3.64 | 0.219 ± 0.013 | 91.7% | 91.1% | 88.8% |
| Standard | 16 | 0.21 | 0.542 ± 0.028 | 92.0% | 66.4% | 66.7% |
| Identity | 16 | 1.28 | 0.282 ± 0.033 | 87.5% | 86.7% | 86.6% |

Findings:

- **At 16 shots, standard init stalls and identity blocks keep learning.** Standard ends at test loss 0.542, 2.8x its exact control (0.196), and stays near 0.57 from epoch 4 to 12. Identity blocks end at 0.282, 1.5x their control (0.187). The seed ranges do not overlap (0.502–0.569 vs. 0.242–0.322).
- **At 128 shots, standard init is slower rather than stuck.** It ends at 0.337 vs. 0.219 for identity blocks and is still improving at epoch 15.
- **At 1,024 shots there is no clear difference.** 0.232 vs. 0.209, with overlapping seeds.
- **Init SNR tracks the damage.** Identity blocks have about 6x higher SNR at every shot count, because their gradients are larger while the shot noise is about the same. Standard init drops below SNR 1 between 1,024 and 128 shots; identity blocks stay above 1 even at 16. As in Experiment 2, part of the larger gradient comes from the high initial loss of the identity start, not only from avoiding the plateau.
- **Exact-readout accuracy hides the failure.** At 16 shots, standard init still scores 92.0% with exact readout, above identity blocks (87.5%), but only 66.4% when predictions are also read out with 16 shots (identity: 86.7%). Its ⟨Z₀⟩ values fall on the correct side of the threshold but too close to it to resolve with few shots. Always report finite-shot readout accuracy.
- **Even noise-free training leaves standard init fragile at readout.** The exact controls drop to 81.3% (standard) and 90.1% (identity) under 16-shot readout.
- **Takeaway:** identity blocks pay off when shots are scarce (128 or fewer here), not with an exact simulator or 1,024 shots. They reduce the damage from shot noise but do not remove it. Evidence is one easy dataset, one circuit size and 3 seeds.

Method note: a ⟨Z₀⟩ estimate from S shots is exactly 2·Binomial(S, p)/S − 1 with p = (1 + ⟨Z₀⟩)/2, so `ShiftSimulator` computes all shifted expectation values exactly and then samples shots. The script checks it against PennyLane backprop before the sweep, for both initializations (max error 7.5e-08). The full sweep takes about 5.3 minutes with 5 workers; native PennyLane finite-shot parameter-shift would take an estimated 80 minutes per run (extrapolated from timed single-sample gradients). Reuse this class for further shot-noise experiments.

## Future Roadmap

Planned experiments, in priority order. **None of these scripts exist yet.** Follow the same conventions as Experiments 1–3: fixed seeds, standalone `experiment_NN_<topic>.py`, `results/expNN_*` outputs (150 dpi `Agg` PNG, JSON metrics, CSV logs), and a terminal summary table. Update this file and `README.md` after each one.

### Experiment 4 — Data re-uploading (`experiment_04_data_reuploading.py`)

Question: does re-uploading the inputs change the gradient scaling or the finite-shot advantage of identity-block initialization?

- Circuit: repeat `[AngleEmbedding(x, RY) + variational block]` L times (start L = 2 and L = 3) instead of encoding x once.
- Variational block: depth-3 `StronglyEntanglingLayers`; identity variant is the same 3 layers + adjoint 3 layers (separate tensors, equal at init) for each block, so at init the circuit is L repeated encodings (a deterministic, data-dependent output).
- Sweep: qubits 4, 8, 10, 12; standard vs. identity; 3 seeds (42, 43, 44); same make_moons split as Experiment 1.
- Readout: `logit = a⟨Z₀⟩ + b`, a = 5, b = 0, and a second arm with a = 1 (or frozen a) to separate readout saturation from the plateau.
- Log: Init Var(g) (quantum params, full train set), d⟨Z₀⟩/dθ variance, exact training (15–40 epochs) and finite-shot training at 16 / 128 / 1024 shots (same SNR metric as Experiment 3).
- Implementation: extend `ShiftSimulator` with a schedule that interleaves embedding layers and their shifted copies; validate against PennyLane backprop (limit 1e-5) before the sweep, as in Experiment 3. Three scripts already duplicate the data/circuit/simulator code; factor it into `qml_common.py` at the start of this experiment.
- Deliverables: `results/exp04_*.png/json/csv`; compare initial Var(g) vs. n, 16-shot loss/accuracy and init SNR with Experiments 2–3.
- Success signal: identity blocks keep SNR > 1 at ≤ 16 shots and close the accuracy gap to the exact control; or re-uploading changes the Var(g) slope versus n.

### Experiment 5 — Quantum phase classification (`experiment_05_quantum_phase_classification.py`)

Question: does the Experiment 3 identity-block advantage survive on a physics task with quantum-state inputs?

- Model: 1D transverse-field Ising model H = −J Σ ZᵢZᵢ₊₁ − h Σ Xᵢ (periodic boundary), n = 6–10 qubits, exact diagonalization (`scipy.linalg.eigh` or sparse `scipy.sparse.linalg.eigsh`) for ground states over h/J ∈ [0.2, 2.0]; labels: ferromagnetic (h/J < 1) vs. paramagnetic (h/J > 1). Either drop a window around the critical point h/J = 1 or report accuracy with and without it.
- Features: 2–4 scalar state features per sample (e.g. ⟨Z₀Z₁⟩, ⟨Z₀Z₂⟩, ⟨X₀⟩) so the existing angle-encoding VQC applies directly; optionally add raw computational-basis measurement samples for a shot-limited variant.
- Sweep: 8 qubits, standard vs. identity-block init, 3 seeds, 144 train / 96 test states, exact training and 16 / 128 / 1024-shot training, exact vs. finite-shot readout.
- Log: init Var(g), init SNR, final test loss, exact and finite-shot test accuracy, and error rate near the phase boundary.
- Deliverables: `results/exp05_*.png/json/csv`; figure with phase diagram/labels, loss curves and shot-noise accuracy.
- Success signal: > 90% test accuracy and finite-shot accuracy within a few points of exact readout; identity blocks reduce finite-shot degradation as in Experiment 3.

### Experiment 6 — Scaling past 20+ qubits on a 64 GB desktop PC (`experiment_06_qubit_scaling.py`)

The MacBook Air stays capped at ≤ 14 qubits. Run this experiment only on the 64 GB desktop PC, with a RAM guard.

- Memory: a statevector needs 2ⁿ complex amplitudes. With complex64 (8 bytes) that is 8.4 MB at 20 qubits, 134 MB at 24, 2.1 GB at 28, 8.6 GB at 30 and 34 GB at 32; complex128 doubles it. Backprop stores intermediate states per layer/gate, so multiply by batch size × depth.
- Implementation: move from `default.qubit` to `pennylane-lightning`'s `lightning.qubit` (C++/OpenMP) or a GPU backend if one is present; use complex64 weights/states where supported; use `diff_method="adjoint"` (constant memory in depth, expectation values only; verify support on the installed PennyLane/backend) or parameter-shift for analytic gradients; keep batches at 1–8 samples; cap workers so total RSS stays under ~48 GB.
- Milestones: n = 16, 18, 20, 22, 24, 26; log peak RSS, wall time per epoch and Init Var(g) for standard vs. identity init (a = 5, b = 0, make_moons). Record the largest n that trains 15 epochs under 30 minutes.
- Finite shots: `ShiftSimulator` is O(n_params × 2ⁿ) memory per batch, so it only helps while statevectors fit; above that, use hardware or sampling-based estimators.
- Beyond ~28–30 qubits: statevector simulation stops being practical even on 64 GB. Move to tensor-network/MPS simulators (low-entanglement circuits), Pauli-propagation methods or real quantum hardware.
- Deliverables: `results/exp06_*.png/json/csv` plus a measured memory/time table appended to this file.

### Smaller follow-ups

- More seeds (≥ 10) and more datasets (e.g. circles, spirals, small tabular sets ≤ 1,000 samples) to tighten error bars.
- Optimizer ablation: plain SGD (no Adam rescaling) and gradient clipping, to test whether identity blocks then help on the exact simulator as well.
- Freeze `a` or initialize `a = 1` to separate the readout-saturation contribution from the true plateau gap.
- Hardware-noise model (depolarizing gate noise, readout flips) with the same 16 / 128 shot budgets.
