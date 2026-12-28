# CLAUDE.md

Project guidance for AI coding agents and humans working in this repository.

## Hardware rules

Development runs on a **MacBook Air M4 (16 GB RAM, 256 GB SSD)**. Treat these as hard rules:

- **Keep local experiments at ≤ 14 qubits.** A statevector needs 2^n complex amplitudes, so 14 qubits is already 16,384 amplitudes per circuit evaluation. Do not run 15+ qubit simulations locally.
- **Save plots cleanly to `results/`.** Use the non-interactive `Agg` backend, never `plt.show()`, use `constrained_layout`, a white background, 150 dpi PNG, and a descriptive name (`expNN_summary.png`).
- **Avoid large datasets.** Use small benchmarks (a few hundred to ~1,000 samples, e.g. `make_moons`) and mini-batches. Do not download or generate large datasets for local runs.
- Keep each experiment short (target: under ~5 minutes; exceptions are Experiment 4 at ~24 minutes, Experiment 3b at ~15, Experiment 3c at ~12, Experiment 3d at ~53, Experiment 3e at ~40, Experiment 3f at ~19 and Experiment 5 at ~12) and log metrics so runs do not need to be repeated.
- Keep memory use low: `float32` PyTorch tensors, batched circuit evaluation, and `torch.no_grad()` for evaluation.
- Do not commit `.venv/` or large binary artifacts.

## Environment

- Always use the project virtual environment: `.venv/bin/python experiment_NN_*.py`.
- Python 3.9 (arm64), PennyLane 0.38.0 (`default.qubit`), PyTorch 2.8.0, scikit-learn 1.6.1, matplotlib 3.9.4, NumPy 1.26.4.
- `requirements.txt` holds the pinned versions. `autoray==0.7.2` is pinned because PennyLane 0.38.0 imports `autoray.autoray.NumpyMimic`, which autoray 0.8 removed. Do not upgrade autoray without also upgrading PennyLane.
- CPU-only stack: `default.qubit` simulator (Experiments 1–3) and `default.mixed` density-matrix simulator (Experiment 4) with the PyTorch interface and `diff_method="backprop"`.

## Experiment conventions

- Experiment scripts live in the repo root and are named `experiment_NN_<topic>.py`.
- Each script is standalone and reproducible: fixed seeds, fixed data split, creates `results/` if it is missing.
- Every script writes its outputs to `results/`:
  - `expNN_summary.png` (or `expNN_<topic>.png`, as in Experiments 2–4) for the main figure (150 dpi),
  - `expNN_metrics.json` for the full summary,
  - `expNN_epoch_log.csv` and `expNN_init_gradients.csv` for raw logs.
- Print a concise summary table to the terminal at the end of a run.
- Log both accuracy and optimization diagnostics (loss, gradient mean and variance) so barren-plateau effects are visible.

## Repository & docs

- `README.md` is the public overview: the five-experiment story, figures, exact reproduction commands, and limitations.
- `.gitignore` excludes `.venv/`, `__pycache__/`, `.DS_Store`, `.freebuff/` and temp/scratch files. All scripts, `CLAUDE.md`, `README.md` and the full `results/` directory (PNG/JSON/CSV) are tracked so figures and logs can be checked without rerunning.
- Do not hand-edit files in `results/`; rerun the matching script so logs and figures stay consistent.

## Current experiments

- `experiment_01_barren_plateau.py` — VQC (4/8/12 qubits, depth 6) vs. a small classical MLP on `make_moons`; logs accuracy over 40 epochs and initial gradient statistics.
- `experiment_02_identity_blocks.py` — standard vs. identity-block initialization (4/8/12 qubits, depth 6, 3 seeds each) with trainable readout `logit = a⟨Z₀⟩ + b`; logs Init Var(g), final test loss and test accuracy.
- `experiment_03_shot_noise.py` — standard vs. identity-block initialization under finite-shot parameter-shift training (10 qubits, shots 1024/128/16 + exact control, 3 seeds each); logs init gradient SNR, final test loss, and test accuracy with exact and finite-shot readout.
- `experiment_03b_circuit_controls.py` — Experiment 3 with the missing control: standard 6 layers vs. the mirrored circuit with identity, small-angle or random start (10 qubits, no gate noise; 16 shots with 20 seeds, 128 shots and exact with 10). `--validate-only` checks the simulator against PennyLane.
- `experiment_03c_circuit_ablation.py` — which circuit feature causes the Experiment 3b advantage: six circuits from standard to mirrored, all with random starts (10 qubits, 16 shots with 20 seeds, exact with 10), plus a head-start test on new seeds. `--validate-only` checks the simulator; `--analyze-only` redoes statistics and figure from saved runs.
- `experiment_03d_size_depth.py` — standard, mirrored and matched (same CNOT ranges, not inverted) circuits at 6, 8, 10, 12 qubits and 4, 6, 8 layers, random starts on new seeds (16 shots with 20 seeds, exact with 10). `--validate-only` checks the simulator and times runs; `--analyze-only` redoes statistics and figure.
- `experiment_03e_start_scrambling.py` — whether a less scrambled start causes the mirrored advantage: sets the local share of random starts directly in the mirrored and matched circuits (10 qubits with 20 seeds, 12 with 12, 16 shots). `--validate-only` checks the simulator; `--analyze-only` redoes statistics and figure.
- `experiment_03f_other_datasets.py` — standard, matched and mirrored circuits on two moons, circles, breast cancer and digits 3 vs. 8 (6, 8, 10 qubits, random starts; 16 shots with 20 seeds, exact with 10). `--validate-only` checks the simulator and times runs; `--analyze-only` redoes statistics and figure.
- `experiment_04_hardware_noise.py` — standard vs. identity-block initialization under depolarizing gate noise on `default.mixed` (6 qubits, p = 0 / 0.005 / 0.01 / 0.02, 3 seeds each, 20 epochs); logs Init Var(g), final test loss and accuracy vs. noise. `--timing-check` validates the setup and times one epoch without writing results.
- `experiment_04b_circuit_controls.py` — four arms (standard 6 and 3 layers, mirrored 3+3 with identity or random start) that separate initialization from circuit structure under gate noise (6 qubits, p = 0 / 0.003 / 0.01 / 0.02 per CNOT, 10 seeds); exact training, exact / 128 / 16-shot readout. `--validate-only` checks the simulator against PennyLane.
- `experiment_05_noisy_shot_training.py` — finite-shot parameter-shift training under gate noise for five arms (standard 6 and 3 layers; mirrored 3+3 with identity, small-angle or random start; 6 qubits, p = 0 / 0.003 / 0.01 / 0.02 per CNOT, 16 / 128 / exact shots, 20 seeds), compared at an equal shot budget. `--validate-only` checks the simulator and times one run.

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
- **Caveat: the two arms are different circuits, not only different initializations.** In the 3+3 identity circuit, the third CNOT ring and its inverse are adjacent and always cancel, also after training. Of its 6 rings, 4 have an effect: 16 / 32 / 48 effective CNOTs at 4 / 8 / 12 qubits, vs. 24 / 48 / 72 for standard. Differences between the arms therefore mix initialization with circuit structure. Experiment 4b adds the missing control (the same 3+3 circuit with independently drawn θ_A and θ_B), at 6 qubits; Experiment 3b does the same at 10 qubits with few shots.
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
- **Caveat: circuit structure is not controlled.** As in Experiment 2, the middle two CNOT rings of the identity circuit always cancel (40 effective CNOTs vs. 60 for standard at 10 qubits), so this experiment cannot attribute the advantage to initialization alone. Experiment 3b adds the control.
- **Takeaway:** identity blocks pay off when shots are scarce (128 or fewer here), not with an exact simulator or 1,024 shots. They reduce the damage from shot noise but do not remove it. Evidence is one easy dataset, one circuit size and 3 seeds. **Experiment 3b revises this:** most of the 16-shot advantage comes from the mirrored circuit, not from the initialization, and the gap at 128 shots is smaller than measured here.

Method note: a ⟨Z₀⟩ estimate from S shots is exactly 2·Binomial(S, p)/S − 1 with p = (1 + ⟨Z₀⟩)/2, so `ShiftSimulator` computes all shifted expectation values exactly and then samples shots. The script checks it against PennyLane backprop before the sweep, for both initializations (max error 7.5e-08). The full sweep takes about 5.3 minutes with 5 workers; native PennyLane finite-shot parameter-shift would take an estimated 80 minutes per run (extrapolated from timed single-sample gradients). Reuse this class for further shot-noise experiments.

### Experiment 3b: is the Experiment 3 advantage the start or the circuit? (2026-12-27)

Setup:

- **Arms:** the two of Experiment 3 (`standard6` and `mirrored_identity`) plus the same mirrored circuit with a random start (`mirrored_random`, the missing control) and with a small-angle start (`mirrored_small`, 0.1× the base draw, as in Experiment 5). All have 180 parameters; `standard6` has 60 CNOTs, the mirrored circuit 40 (its cancelling middle rings are left out).
- **Training:** as in Experiment 3: 10 qubits, no gate noise, parameter-shift gradients, batch 32, Adam lr 0.05, readout a = 5, b = 0. The main setting (16 shots) has 20 seeds (42–61) and 30 epochs; 128 shots and exact gradients have 10 seeds and 15 epochs.
- **Main metric, fixed before the run:** accuracy at epoch 15 of 16-shot training with 16-shot readout. Start effect = identity − random on the mirrored circuit; circuit effect = mirrored − standard 6 with random starts. The two add up to the Experiment 3 gap. Differences are paired by seed with uncorrected 95% t intervals.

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

Findings:

- **Most of the Experiment 3 advantage comes from the circuit.** With 20 seeds the gap between identity and standard 6 is 20.7 points [+18.6, +22.9], confirming Experiment 3 (86.7% vs. 66.4%). The mirrored circuit with a random start already gains 17.0 of them, 82%. The identity start adds 3.8 points [+0.7, +6.8].
- **The identity start mainly speeds up learning and avoids bad runs.** Its lead over the random start is 9.6 points at epoch 5, 3.8 at epoch 15 and 2.5 at epoch 30. The median paired difference at epoch 15 is only 1.8 points: two of the 20 random starts were still below 75%, no identity start was.
- **With more shots the start no longer helps.** At 128 shots the identity start is 1.7 points below the random start [−3.1, −0.3] with higher test loss. With exact gradients it has higher loss in all 10 seeds and no clear accuracy difference.
- **Initial SNR does not explain the circuit effect.** Standard 6 and the randomly started mirrored circuit begin with almost the same 16-shot SNR (0.21 vs. 0.26) but end 17 points apart. There is no gate noise here, so it is not that fewer CNOTs add less noise. Experiment 3c looks for the reason.
- **The standard circuit is fragile even without shot noise in training.** With exact gradients and 16-shot readout it reaches 81.7%, against 89.6% for the randomly started mirrored circuit. Training with 16 shots costs it another 16.9 points, and the mirrored arms 3.1–4.3 (same 10 seeds).
- **The small-angle start is close to the identity start.** It is 0.9 points lower at epoch 15 [−2.1, +0.2]; its lead over the random start is not clear (+2.8 [−0.2, +5.9]).
- **Experiment 3 overstated the gap at 128 shots.** Over 10 seeds the standard test loss is 0.262 (range 0.187–0.324), not 0.337, and the identity arm is only 1.6 points ahead [+0.2, +3.1].
- **Takeaway.** The large few-shot advantage credited to identity-block initialization is mostly an advantage of the mirrored circuit. The start itself helps with very few shots, mainly early in training and by avoiding stuck runs. Evidence is still one easy dataset.

Method notes:

- `TwoSidedSimulator` combines the states after each rotation layer with the unitary that remains after it, so no shifted circuit is simulated. It is about 10× faster than `ShiftSimulator` and matches PennyLane to 1.6e-06 in single precision (limit 1e-5).
- It uses the Experiment 3 weights and shot-noise seeds. Exact-gradient standard training reproduces the saved Experiment 3 losses to 1e-5; 16-shot runs match for the first epochs and then drift apart, because one shot rounded differently changes everything after it.
- 160 runs take about 15 minutes with 5 workers, above the 5-minute target; more workers do not help because they compete for memory bandwidth.
- The gaps at epoch 5, medians, and the cost of 16-shot training are computed from `exp03b_metrics.json`; the script does not print them.
- Artifacts: `results/exp03b_summary.png`, `exp03b_metrics.json` (all runs, including test ⟨Z₀⟩), `exp03b_epoch_log.csv`, `exp03b_init_gradients.csv`.

### Experiment 3c: why does the mirrored circuit train better with few shots? (2026-12-27)

Setup:

- **Arms:** six circuits with 6 rotation layers (180 parameters), all with random starts. R is a rotation layer, a number is a ring of 10 CNOTs with that range, ⁻¹ its inverse. The first five form a ladder from the standard to the mirrored circuit of Experiment 3b, changing one feature per step. The sixth is mirrored but keeps 60 CNOTs.
- **Training:** as in Experiment 3b: 10 qubits, no gate noise, 15 epochs; 16-shot training with 20 seeds (42–61) and exact training with 10. The standard and mirrored arms reproduce their Experiment 3b runs exactly.
- **Main metric, fixed before the run:** accuracy at epoch 15 with 16-shot readout. Differences are paired by seed with uncorrected 95% t intervals.
- **Predictions written before the run:** if fewer CNOTs help, accuracy rises with every removed ring. If mirroring helps, both mirrored circuits do well.
- **Local share** (added after seeing the results): Z₀, evolved back through the circuit, is a sum of Pauli strings. The local share is the squared weight on strings that involve at most 3 of the 10 qubits; 0.35% means fully scrambled.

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

Findings:

- **It takes both: mirrored rings and few of them.** At the same 40 CNOTs, inverting the second half gains 14.0 points [+8.8, +19.1]. With 60 CNOTs, mirroring gains nothing (−0.5 [−3.1, +2.0]). Neither prediction explains this alone.
- **Fewer rings also help without mirroring, but less.** Going from 6 to 4 rings with ranges 1-2-3-4 gains 9.6 points [+5.1, +14.0]. The ranges matter too: 1-2-2-1 is 6.5 points worse than 1-2-3-4 [−11.3, −1.7].
- **Most of the difference is resistance to shot noise.** Training with 16 shots instead of exact gradients costs the 40-CNOT mirrored circuit 3.6 points and every other circuit 13–17 (same 10 seeds). With exact training the circuits are closer: 89.6% vs. 79.4–88.1%.
- **Successful runs unscramble the circuit.** Almost all random starts are fully scrambled. Runs that reach high accuracy end with much of the signal on few qubits; stuck runs stay scrambled (rank correlation between final local share and accuracy 0.91 over 120 runs). This is a correlation: the local share may be a result of learning rather than its cause, and within the 40-CNOT mirrored arm it does not predict accuracy (0.00).
- **The mirrored circuit often starts slightly less scrambled.** Its mean local share at the start is 2.3%, against 0.3–0.4% for the others. 14 of its 20 starts are above 0.5%, against 0–3 of 20 elsewhere.
- **That head start explains part of the advantage.** In a follow-up on new seeds with the prediction written first, mirrored circuits with a slightly local start end 6.9 points above those with a scrambled start [+1.6, +12.1]. The evidence is moderate: a rank test gives p = 0.057. From scrambled starts the mirrored circuit still beats the 1-2-2-1 circuit with the same angles by 7.4 points [+1.7, +13.1]. **Experiment 3e revises this:** with the scrambling set directly, removing the head start changes the gap little.
- **The halves do not learn to cancel.** After training, paired rotation layers are no closer to being inverses of each other than at the start, so the circuit does not train itself towards the identity.
- **SNR follows rather than predicts.** All arms start at SNR 0.18–0.24. It rises to 0.33 in the mirrored circuit and stays at 0.19 in the two 60-CNOT circuits.
- **Takeaway.** With few shots, use few CNOT rings and let the second half undo the first. A plausible reason, only partly tested, is that such a circuit scrambles the measured signal less, so learning gets going before shot noise buries it. The head start accounts for at most about half of the gap to the matched 1-2-2-1 circuit (14.0 points overall, 7.4 from scrambled starts, measured on different seeds). Evidence is one dataset, one size (10 qubits) and one depth; Experiment 3d repeats it on new seeds and at other sizes and depths, and Experiment 3e tests the head start directly.

Method notes:

- `--analyze-only` recomputes statistics, local shares and the figure from the saved runs; `--validate-only` checks the simulator against PennyLane (worst error 7.2e-07).
- The sweep has 180 runs (about 9 minutes with 5 workers); the head-start test adds 60 runs (about 3 minutes).
- The head-start test draws 150 new starts (seeds from 1000) and takes the first 20 with a local share below 0.5% and the first 20 above 1%. Each group is 39% of all starts.
- The cost of 16-shot training, the 6-to-4-ring difference, the rank statistics and the check for cancelling halves were computed separately from `exp03c_metrics.json`; the script does not print them.
- Artifacts: `results/exp03c_summary.png`, `exp03c_metrics.json` (all runs, final weights, head-start test), `exp03c_epoch_log.csv`, `exp03c_init_gradients.csv`.

### Experiment 3d: does the mirrored advantage hold at other sizes and depths? (2026-12-27)

Setup:

- **Arms:** the standard circuit, the mirrored circuit, and a matched circuit with the same CNOT ring ranges as the mirrored one but without the inversion (the 1-2-2-1 circuit of Experiment 3c). With L rotation layers, the last two have L − 2 rings and the standard circuit L.
- **Conditions:** 6, 8, 10 and 12 qubits at 6 layers; 4, 6 and 8 layers at 10 qubits. Random starts, no gate noise, training as in Experiment 3c.
- **Seeds:** 62–81 for 16-shot training, 62–71 for exact training. None were used before, so the 10-qubit, 6-layer case is an independent repeat of Experiment 3c.
- **Main metric, fixed before the run:** accuracy at epoch 15 of 16-shot training with 16-shot readout, paired by seed, uncorrected 95% t intervals.
- **Predictions written before the run:** the mirrored circuit wins clearly again at 10 qubits and 6 layers; there is no clear advantage at 6 qubits and a clear one at 12; its lead over the matched circuit disappears at 8 layers and is smaller at 4 layers than at 6.

Accuracy with 16-shot training and readout:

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

Findings:

- **The advantage repeats on new seeds, but smaller.** At 10 qubits and 6 layers the mirrored circuit leads the matched one by 9.3 points [+3.9, +14.7]; Experiment 3c found 14.0. Over all 40 seeds it is 11.6 [+8.0, +15.2], and 15.1 [+11.8, +18.3] over the standard circuit.
- **It grows with the number of qubits.** Against the matched circuit it is absent at 6 qubits, unclear at 8 (+2.0 [−0.1, +4.2]) and 20.9 points at 12 [+13.9, +28.0], which is 11.6 more than at 10 [+3.0, +20.3].
- **The mirrored circuit keeps most of its accuracy as circuits get wider.** From 6 to 12 qubits it falls from 88.4% to 81.5%. The standard circuit falls from 89.2% to 54.6%, close to guessing, and the matched one to 60.6%.
- **The advantage has a depth limit.** At 8 layers it is gone (−0.8 [−1.8, +0.2]): all three circuits stay near 65% and none of the 60 runs reaches 75%. Mirroring does not rescue a circuit with 3 rings per half.
- **The shallowest mirrored circuit is the best one at 10 qubits.** With 4 layers and 20 CNOTs it reaches 85.5%, with little spread. Its lead over the matched circuit is 4.1 points [+0.9, +7.4]. That is less than at 6 layers, as predicted, but the difference is not clear (−5.1 [−11.3, +1.0]).
- **At 12 qubits the gap is specific to few-shot training.** With exact gradients the mirrored circuit is only 1.8 points ahead of the matched one [−1.0, +4.6]. Training with 16 shots costs it 10.5 points, the other two 26–28.
- **The advantage appears where the mirrored circuit starts less scrambled.** At 6 qubits and at 8 layers all its random starts are fully scrambled and it has no advantage. At 8, 10 and 12 qubits 4, 10 and 17 of 20 starts are less scrambled than that, and the advantage grows in the same order. At 4 layers most matched starts are also less scrambled, and the gap is small. This fits the head-start explanation of Experiment 3c, but it rests on six conditions, and Experiment 3e shows that the head start is not the main cause. Within the 12-qubit arm the starting value does not predict accuracy (rank correlation 0.11).
- **Two details of Experiment 3c do not repeat exactly.** Training with 16 shots cost the mirrored circuit 3.6 points there and 9.6 here (6.6 [3.7, 9.5] over 20 seeds), because 4 of 20 runs got stuck instead of 2. Its final local share did not predict accuracy there (0.00) but does here (0.72).
- **Takeaway.** With few shots and random starts, use a shallow mirrored circuit; the benefit grows with the number of qubits and is lost once each half has 3 CNOT rings (tested at 10 qubits). Evidence is still one easy dataset and 15 epochs, so circuits that are only slow are not separated from circuits that are stuck.

Method notes:

- `TwoSidedSimulator` (Experiments 3b and 3c) is used up to 10 qubits. `ForwardSimulator` gives the same values and takes 380 ms instead of 800 ms per training step at 12 qubits. Both were compared at all six conditions (largest difference 1.4e-06), and the script checks the one it uses against PennyLane (worst error 1.1e-06, limit 1e-5). Exact training with seed 42 reproduces Experiment 3c to 1e-06.
- 540 runs took 53 minutes with 5 workers, far above the 5-minute target; most of it is the 12-qubit condition. `--analyze-only` redoes statistics and figure from the saved runs; `--validate-only` checks the simulator and times single runs.
- "Less scrambled" means a local share above 1.5 times the fully scrambled value (17%, 2.7%, 0.35% and 0.04% at 6, 8, 10 and 12 qubits). At 6 qubits this measure is coarse, because 3 of 6 qubits is not very local.
- The pooled values, start counts, rank correlations and the cost of 16-shot training were computed separately from the metrics files; the script does not print them.
- Artifacts: `results/exp03d_summary.png`, `exp03d_metrics.json` (all runs, final weights, test ⟨Z₀⟩), `exp03d_epoch_log.csv`, `exp03d_init_gradients.csv`.

### Experiment 3e: does a less scrambled start cause the mirrored advantage? (2026-12-28)

Setup:

- **Idea:** in Experiments 3c and 3d the mirrored circuit won where its random starts were less scrambled. That is only a correlation, so here the scrambling is set directly. From each random start, the angles move along the gradient of the local share (the part of the measured signal on at most 3 qubits, see Experiment 3c) until it reaches a chosen value. This takes average changes of only 0.01–0.10 rad.
- **Arms:** the mirrored and the matched circuit of Experiment 3d (same CNOT ranges, second half not inverted), 6 layers, no gate noise, 16-shot training and readout, 15 epochs. Circuit, seed, data order and shot-noise stream stay the same across starts.
- **Seeds:** 82–101 at 10 qubits, 82–93 at 12 qubits, none used before.
- **Control:** a random change of the angles, as large as the one that sets 5% (matched) or fully scrambled (mirrored). It barely moves the local share.
- **Predictions written before the run:** if the start matters, accuracy rises with the local share in both circuits and the random change does nothing. If the start explains the whole advantage, both circuits do equally well at equal local share.
- **Statistics:** accuracy at epoch 15, paired by seed, uncorrected 95% t intervals.

Accuracy with 16-shot training and readout:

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

Findings:

- **A less scrambled start does cause better training.** At 10 qubits, going from a fully scrambled start to 5% raises accuracy by 11.5 points in the matched circuit [+7.6, +15.5] and by 7.2 in the mirrored one [+3.1, +11.4].
- **But it does not explain the mirrored advantage.** From equally scrambled starts the mirrored circuit still leads by 9.2 points at 10 qubits [+4.8, +13.6] and by 20.9 at 12 [+12.5, +29.3]. With random starts the lead at 10 qubits is 11.8, so removing the head start takes away 2.6 points, which is not clearly different from zero [−2.9, +8.2].
- **A strong head start narrows the gap but does not close it.** With both circuits at 5% the mirrored one leads by 4.9 points [+1.1, +8.6], 6.9 less than with random starts [+0.4, +13.4]. That is far less scrambled than its usual random start (median 0.6%).
- **One prediction failed: the random change also helped.** It raised the matched circuit by 4.7 points [+0.9, +8.5] although its local share did not move (mirrored: +2.7 [−0.5, +5.8]). Results are that sensitive to the exact angles, or the random starts of these seeds were unlucky. Compared with this control instead of the scrambled start, 5% still gains 8.0 points in the matched circuit [+2.9, +13.1].
- **At 12 qubits the effect of the start is uncertain.** Raising the share to 0.5% helps the matched circuit (+9.7 [+1.0, +18.3]) but not the mirrored one (−1.7 [−11.6, +8.3]). With 12 seeds the remaining gap of 9.6 points is not clear either [−2.5, +21.6].
- **The mirrored circuit gets out of the scrambled state by itself.** From fully scrambled starts at 10 qubits its median local share rises to 36% within 15 epochs; the matched circuit stays at 0.4%. Even from a 5% start, the matched circuit first falls back to 1.3% before it recovers.
- **A possible reason: the way out is shorter.** At equally scrambled starts, the local share of the mirrored circuit reacts about twice as strongly to the angles (gradient norm 1.97×, p = 8e-05), and a 5% start is about a third closer (0.64×, p = 2e-04). This was measured after seeing the results, and within each circuit neither number clearly predicts which runs succeed.
- **Takeaway.** The start matters, but the mirrored circuit wins mainly because of how it trains, not because of where it starts. This corrects the reading of Experiments 3c and 3d, which gave the head start a larger role. Evidence is one easy dataset, 16 shots and 6 layers; Experiment 3f repeats the comparison of the circuits on three more datasets.

Method notes:

- The gradient-based setting of the local share is accurate to 2%. An independent function from Experiment 3d gives the same values, and the simulator matches PennyLane to 7.4e-07.
- The comparison with the random change and the reaction of the local share to the angles were added after seeing the results. Both are computed by the script and marked as such in its docstring.
- Setting a start changes the angles in a chosen direction, so it may change other properties too. The first-step SNR rises only from 0.22 to 0.31 (matched) and from 0.23 to 0.35 (mirrored) between scrambled and 5% starts.
- 248 runs took 40 minutes with 5 workers, above the 5-minute target; setting the 12-qubit starts takes about 10 of them. `--analyze-only` redoes statistics and figure from the saved runs; `--validate-only` checks the simulator.
- Median local shares during training, first-step SNR and the rank correlations were computed separately from the metrics file; the script does not print them.
- Artifacts: `results/exp03e_summary.png`, `exp03e_metrics.json` (all runs, final weights, test ⟨Z₀⟩), `exp03e_epoch_log.csv`, `exp03e_starts.csv`.

### Experiment 3f: does the mirrored advantage hold on other data? (2026-12-28)

Setup:

- **Datasets:** circles (2 features, repeated over the qubits like two moons), breast cancer and handwritten digits 3 vs. 8 (both real, from scikit-learn; principal components, one per qubit), plus two moons as a control. Each has 240 samples (120 per class), 144 for training and 96 for testing. On the real datasets more qubits also mean more features.
- **How they were chosen:** a pilot trained only the standard circuit with exact gradients, to check that the data can be learned. The matched and mirrored circuits were not run before the script and its predictions were written.
- **Arms:** the standard, matched and mirrored circuits of Experiment 3d with 6 layers, random starts and no gate noise, at 6, 8 and 10 qubits.
- **Seeds:** 102–121 for 16-shot training, 102–111 for exact training, none used before. A seed gives the same starting angles on every dataset, so the datasets are not independent repeats; the mean over the new datasets is therefore taken per seed.
- **Main metric, fixed before the run:** accuracy at epoch 15 of 16-shot training with 16-shot readout, paired by seed, uncorrected 95% t intervals.
- **Predictions written before the run:** at 10 qubits the mirrored circuit beats both others on every new dataset; there is no clear advantage at 6 qubits; with exact training the advantage is smaller. If it needed repeated features, it would appear on circles but not on the real datasets.

Accuracy with 16-shot training and readout:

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

Findings:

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

Method notes:

- The two-moons runs use the data and shot streams of Experiment 3d; seed 62 reproduces its saved runs exactly at 8 and 10 qubits. The simulator matches PennyLane to 8.1e-07 on all datasets.
- Scaling and principal components are fitted on the training set only, and no test sample also occurs in the training set. The real datasets have a few outliers (up to 8.8 standard deviations), which wrap around as rotation angles; they were not clipped.
- XOR and digits 4 vs. 9 were also in the pilot and were left out as easier variants.
- 1,080 runs took 19 minutes with 5 workers, above the 5-minute target. `--analyze-only` redoes statistics and figure from the saved runs; `--validate-only` checks the simulator and times single runs.
- The comparison with the two-moons lead and the cost of 16-shot training (first 10 seeds) were computed separately from the metrics file; the script does not print them.
- Artifacts: `results/exp03f_summary.png`, `exp03f_metrics.json` (all runs, final weights, test ⟨Z₀⟩), `exp03f_epoch_log.csv`, `exp03f_init_gradients.csv`.

### Experiment 4: depolarizing gate noise vs. initialization (2026-12-27)

Setup: 6 qubits, depth 6, `default.mixed` density-matrix simulator in complex64. Depolarizing noise is inserted after every gate: single-qubit depolarizing (X/Y/Z each with probability p/3) after the 6 encoding RY gates and after every Rot gate (36 per circuit), and two-qubit depolarizing (15 non-identity two-qubit Paulis each with probability p/15) after every CNOT (36 per circuit). Standard init is 6 layers; identity-block init is 3 layers + 3 inverse layers (separate tensors, equal at init). Both arms have 108 quantum parameters, 78 noisy gates and 6 CNOT rings. Noise levels p ∈ {0, 0.005, 0.01, 0.02}; 3 seeds (42, 43, 44); 20 epochs, batch 32, Adam lr 0.05; readout `logit = a⟨Z₀⟩ + b` (a = 5, b = 0); same make_moons split as Experiments 1–3. Test loss and accuracy use exact density-matrix expectation values, evaluated at epochs 1, 5, 10, 15 and 20. Init Var(g) is the variance of dLoss/dθ over the 108 quantum parameters at initialization on the full training set (a, b excluded). Values are means ± population std over 3 seeds.

| Init | Noise p | Init Var(g) | Init mean abs(g) | Final test loss | Test acc | Final a |
|---|---|---|---|---|---|---|
| Standard | 0 | 6.37e-03 ± 1.4e-03 | 6.08e-02 | 0.094 ± 0.012 | 97.2% ± 0.5% | 8.54 |
| Identity | 0 | 1.66e-02 ± 3.4e-03 | 4.40e-02 | 0.147 ± 0.012 | 96.9% ± 0.9% | 6.57 |
| Standard | 0.005 | 2.92e-03 ± 5.9e-04 | 4.11e-02 | 0.128 ± 0.010 | 96.9% ± 0.9% | 8.99 |
| Identity | 0.005 | 8.67e-03 ± 2.1e-03 | 3.13e-02 | 0.164 ± 0.006 | 95.5% ± 1.0% | 7.14 |
| Standard | 0.01 | 1.36e-03 ± 2.6e-04 | 2.80e-02 | 0.186 ± 0.006 | 95.1% ± 1.0% | 9.26 |
| Identity | 0.01 | 4.58e-03 ± 1.3e-03 | 2.24e-02 | 0.208 ± 0.020 | 92.4% ± 1.3% | 7.62 |
| Standard | 0.02 | 3.04e-04 ± 5.4e-05 | 1.32e-02 | 0.265 ± 0.026 | 92.4% ± 1.8% | 9.61 |
| Identity | 0.02 | 1.31e-03 ± 4.1e-04 | 1.17e-02 | 0.270 ± 0.013 | 90.3% ± 1.3% | 8.61 |

Findings:

- **The noiseless control matches Experiment 2.** At p = 0, standard init ends at test loss 0.094 ± 0.012 and 97.2% ± 0.5% accuracy; identity blocks end at 0.147 ± 0.012 and 96.9% ± 0.9%. Identity blocks have 2.6× larger Init Var(g) (1.66e-02 vs. 6.37e-03) but no accuracy gain, as at 4–8 qubits in Experiment 2.
- **Gate noise shrinks initial gradients in both arms.** From p = 0 to p = 0.02, Init Var(g) drops 21× for standard init (6.37e-03 → 3.04e-04) and 12.7× for identity blocks (1.66e-02 → 1.31e-03); mean |g| drops 4.6× (6.08e-02 → 1.32e-02) and 3.8× (4.40e-02 → 1.17e-02). The identity/standard Var(g) ratio rises with noise: 2.6× (p = 0), 3.0× (0.005), 3.4× (0.01), 4.3× (0.02). The d⟨Z₀⟩/dθ variance stays below standard init at every p (1.87e-04 vs. 1.42e-03 at p = 0; 3.30e-05 vs. 7.56e-05 at p = 0.02; ratio 0.13 → 0.44), so the Experiment 2 pattern remains.
- **Noise mostly shrinks the identity output instead of scrambling it.** Max |⟨Z₀⟩ − cos x₀| at initialization is 0.24–0.29 at p = 0.005, 0.42–0.49 at p = 0.01 and 0.66–0.74 at p = 0.02 (9.5e-07 at p = 0). A fit ⟨Z₀⟩ ≈ f·cos x₀ on 64 training samples gives f = 0.72–0.76, 0.51–0.58 and 0.26–0.34 at these noise levels, with RMS residuals of only 0.01–0.04, so the cos x₀ shape largely survives. The identity initial test loss falls from 1.665 (p = 0) to 1.305, 1.062 and 0.814 as the output shrinks toward 0 (standard init: 0.753 → 0.699). Initial test accuracy is 47.6–52.1% for all configurations.
- **Both models degrade with p, similarly.** Standard init: test loss 0.094 → 0.128 → 0.186 → 0.265 and accuracy 97.2% → 96.9% → 95.1% → 92.4% (−4.9 points from p = 0 to 0.02). Identity blocks: loss 0.147 → 0.164 → 0.208 → 0.270 and accuracy 96.9% → 95.5% → 92.4% → 90.3% (−6.6 points). Relative to p = 0, the loss change is +0.171 (standard) and +0.123 (identity), but identity starts from the higher loss.
- **Identity blocks show no benefit with exact readout, at any p.** Their test loss is higher at p = 0, 0.005 and 0.01 (+0.053, +0.036, +0.022; higher in all 3 seeds at p = 0 and 0.005, in 2 of 3 at p = 0.01) and tied at p = 0.02 (+0.006, 0.270 vs. 0.265; seed std 0.013–0.026). Accuracy is 0.3 points lower at p = 0 (within one test point) and 1.4–2.8 points lower at p = 0.005–0.02. The 2.1-point gap at p = 0.02 comes from one seed (91 vs. 85 of 96 correct); the other two seeds score identically.
- **This does not test whether the Experiment 3 advantage survives gate noise.** That advantage appeared only with limited shots. This run uses exact gradients and exact readout, so there was no advantage at p = 0 to lose. Testing it needs gate noise and finite shots in the same run. Final weights were not saved, so finite-shot readout accuracy cannot be computed afterwards.
- **The identity circuit carries avoidable noise.** Its two middle CNOT rings cancel (removing them changes the p = 0 output by exactly 0, also for unequal θ_A and θ_B), but each of these 12 CNOTs still adds noise. Without them, f at p = 0.02 rises from 0.30 to 0.39 (mean over 3 seeds, about 28% more signal at initialization). A compiler would normally remove them. The effect on trained accuracy is not measured.
- **Training curves.** At p = 0 the standard model trains faster from epoch 1 (test loss 0.354 vs. 0.524). At p = 0.02 both start near 0.56–0.58; identity blocks are slightly lower at epochs 5–15 (0.405 vs. 0.441 at epoch 5; 0.298 vs. 0.305 at epoch 15) but end tied at epoch 20 (0.270 vs. 0.265). Seed std at p = 0.02 is 0.013–0.026 in loss, so these mid-run gaps are small.
- **The readout scale grows with noise.** Final a rises from 8.54 to 9.61 (standard) and 6.57 to 8.61 (identity) from p = 0 to 0.02; the optimizer compensates for the noise-shrunken ⟨Z₀⟩ by raising the readout gain. Identity blocks always finish at the smaller scale. Group-mean final b stays between −0.21 and −0.04 (per-run range −0.33 to 0.01).
- **Takeaway.** At 6 qubits with exact readout and Adam, depolarizing gate noise lowers raw gradients and degrades both circuits, and identity blocks show no benefit. Experiment 5 combines gate noise with shot-limited training. The arms also differ in circuit structure (see the Experiment 2 caveat), so this is a comparison of two circuits, not of initialization alone.

Method and timing note:

- `default.mixed` quirks in PennyLane 0.38: `qml.DepolarizingChannel` accepts one wire only, so the two-qubit channel is `qml.QubitChannel` with 16 explicit Kraus operators (float64 list; the device casts to `c_dtype`). The device runs in complex64 (`c_dtype=np.complex64, r_dtype=np.float32`), about 20% faster than complex128; on 64 validation samples at p = 0.02 the complex64 and complex128 results differ by at most 1.2e-06 in expectation value and 8.9e-07 in gradient. The manual gate-by-gate circuit matches `StronglyEntanglingLayers` / `qml.adjoint` at p = 0 (max error 9.2e-08) and the identity circuit matches cos x₀ to 9.5e-07.
- Timing: one epoch at p = 0 takes 4.2 s (train) + 1.4 s (test pass) single-process; at p = 0.02 it takes 8.7–9.0 s + 3.4 s. In the full sweep with 10 worker processes (1 thread each), noisy runs take 613–705 s and noiseless runs 123–341 s, because the 10-core M4 mixes fast and slow cores and memory bandwidth is shared. Full 24-run sweep wall time: 1439 s (~24 min), above the 5-minute rule in this file. `--timing-check` validates the setup and repeats the 1-epoch timing pass without writing outputs.
- Artifacts: `results/exp04_hardware_noise.png`, `exp04_metrics.json`, `exp04_epoch_log.csv` (480 rows), `exp04_init_gradients.csv` (24 rows).
- The f fits and the comparison without the middle CNOT rings come from a separate one-off check of the initial circuits (seeds 42–44, first 64 training samples). They are not written by the script and are not in `results/`.

### Experiment 4b: initialization vs. circuit structure (2026-12-27)

Setup:

- **Arms:** `standard6` (6 `StronglyEntanglingLayers`, 108 parameters, 36 CNOTs), `standard3` (3 layers, 54 parameters, 18 CNOTs), `mirrored_identity` (3 layers + 3 inverse layers, θ_B = θ_A at init, 108 parameters, 24 CNOTs) and `mirrored_random` (same circuit, θ_A and θ_B drawn independently). The two middle CNOT rings of the mirrored circuit always cancel and are removed.
- **Training:** 6 qubits, same make_moons split, readout (a = 5, b = 0), Adam lr 0.05, batch 32 and 20 epochs as in Experiment 4, but 10 seeds (42–51). Gradients are exact. Limited shots apply only to reading out the test predictions; S-shot accuracy is the exact expected value (binomial sum).
- **Noise:** two-qubit depolarizing with p ∈ {0, 0.003, 0.01, 0.02} after every CNOT, single-qubit depolarizing with p/10 after every RY and Rot. This is milder than Experiment 4, which used the same p on every gate, so the two are only directly comparable at p = 0.
- **Statistics:** differences are paired by seed, with uncorrected 95% t intervals. A control repeats p = 0 and 0.02 with 60 epochs.

| Arm | CNOT noise p | Init Var(g) | Final test loss | Acc, exact readout | Acc, 128 shots | Acc, 16 shots |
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

Findings:

- **Initialization alone has a small, mixed effect.** On the same mirrored circuit, the identity start ends at higher test loss than the random start at every p (+0.026 to +0.030, all intervals exclude 0) but reads out slightly better with 16 shots: +0.9 [−0.0, +1.8], +1.3 [−0.1, +2.7], +1.5 [+0.2, +2.8] and +1.9 [+0.8, +3.0] points at p = 0, 0.003, 0.01 and 0.02. With 128 shots or exact readout it is not better.
- **Most of the robustness to gate noise comes from the circuit, not the initialization.** At p = 0.02 with 16 shots, the identity start beats the 6-layer standard circuit by 6.4 points [+5.4, +7.4]. The randomly started mirrored circuit already gains 4.5 of them [+3.6, +5.5]; it has 24 CNOTs instead of 36.
- **At p = 0.003 there is no clear difference to the 6-layer circuit.** The identity start is +0.4 points [−0.7, +1.6] with 16 shots. The advantage appears at p = 0.01 (+2.6 [+1.3, +3.9]) and above.
- **Fewer gates are not automatically better.** The 3-layer circuit loses the least accuracy to noise (84.7% → 82.6% with 16 shots) but starts lowest and stays below the identity start at every p (by 4.1–7.2 points). It also has half the parameters, so gate count and capacity are not separated.
- **Longer training keeps the picture.** With 60 epochs the loss gap between identity and random start shrinks to +0.008 (p = 0) and +0.007 (p = 0.02), so most of it is slower training. The 16-shot gain stays: +1.1 [+0.2, +2.0] and +2.4 [+1.2, +3.7] points.
- **Takeaway.** When only the readout is shot-limited, the identity start is worth about 1–2 points of 16-shot accuracy; removing a third of the CNOTs is worth more once noise is high. This does not test shot-limited *training* under gate noise, where Experiment 3 found the large advantage. Experiment 5 does, at 6 qubits.

Method notes:

- `PauliSimulator` evolves ⟨Z₀⟩ backwards as a real vector of 4⁶ Pauli coefficients, which does not depend on the input data. Values and gradients match `default.mixed` to 1.8e-13, and `standard6` at p = 0 reproduces the Experiment 4 runs. The sweep takes about 20 s (240 runs, 8 workers). Reuse it for further gate-noise experiments.
- It uses float64 on purpose, as an exception to the float32 rule. In float32, 34 of the 108 initial gradients of the identity start are rounding noise (≤ 1e-7) instead of zero, and Adam amplifies them into real updates. At p = 0 this shifts the final test loss of single runs by up to ~0.01 (checked on seeds 42–44). The identity runs of Experiment 4 are affected; those of Experiments 2–3 probably are too. The shift is small against the gaps reported there.
- Artifacts: `results/exp04b_summary.png`, `exp04b_metrics.json` (includes final weights and test ⟨Z₀⟩), `exp04b_epoch_log.csv`, `exp04b_init_gradients.csv`.

### Experiment 5: shot-limited training under gate noise (2026-12-27)

Setup:

- **Arms:** the four of Experiment 4b plus `mirrored_small`, the same mirrored circuit with all angles set to 0.1× the base random draw (|angle| < 0.32). Its CNOTs cancel at zero angles, so it also starts near the identity. The three mirrored arms differ only in their starting angles.
- **Training:** 6 qubits, parameter-shift gradients from 16 or 128 shots per circuit (plus an exact control), depolarizing noise as in Experiment 4b (p per CNOT, p/10 per single-qubit gate), 20 seeds (42–61), 30 epochs, Adam lr 0.05, batch 32, readout a = 5, b = 0.
- **Main metric, fixed before the run:** test accuracy when predictions are read out with the training shots, at an equal total shot budget (7.5 million shots at 16 shots per circuit, 60 million at 128). That is epoch 15 for the 108-parameter arms and epoch 30 for `standard3`, which has half the parameters. Epoch 30 of all arms is a longer-training control.
- **Statistics:** differences are paired by seed, with 95% t intervals, uncorrected for multiple comparisons.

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

Findings:

- **The circuit matters far more than the start.** At p = 0.02 with 16 shots, the mirrored circuit beats the 6-layer standard circuit by 7.8 points when both start randomly. The identity start adds 1.4 points on top. At p = 0.01 the numbers are 3.4 and 0.7, the latter with an interval that includes 0.
- **The start effect is small and mostly early speed.** At p = 0.02 with 16 shots, the identity start leads the random start by 2.9 points at epoch 5, 1.4 at epoch 15 and 0.8 [−0.3, +1.9] at epoch 30. At p ≤ 0.003 there is no clear effect at epoch 15 or 30.
- **With 128 shots, near-identity starts are worse.** At equal budget the identity start is 1.3–2.1 points below the random start at every p, and the small-angle start 0.5–1.6 points below. The gaps shrink to 0.4–1.0 and 0.2–0.6 points by epoch 30.
- **The small-angle start does about as well as the identity start.** With 16 shots no difference is clear at equal budget. With 128 shots it is 0.7–1.0 points better at p ≤ 0.01. The paired-block construction has no visible advantage over simply starting with small angles.
- **Initial SNR does not predict the final ranking.** The small-angle start has the highest initial SNR everywhere (2.00 vs. 0.98 for the random start at p = 0, 16 shots) without a matching accuracy gain, and at 128 shots the two arms with the highest SNR lose to the random start. This qualifies the Experiment 3 finding that initial SNR tracks the damage.
- **The Experiment 3 advantage does not appear at 6 qubits.** Without gate noise and with 16 shots, identity and standard 6 are tied (89.3% vs. 89.4%); at 10 qubits Experiment 3 found 86.7% vs. 66.4%. Standard init starts at SNR 0.92 here but 0.21 there, so 6 qubits may simply be too easy. This run therefore cannot say whether the 10-qubit advantage survives gate noise, nor whether it comes from the start or the circuit. Experiment 3b answers the second question: mostly the circuit.
- **Shot-limited training hurts the standard circuit most under noise.** At p = 0.02 with 16-shot readout, training with 16 shots instead of exact gradients costs `standard6` 5.6 points and the mirrored arms 2.2–2.7.
- **The 3-layer circuit is limited by capacity.** It barely reacts to noise with 16 shots (83.6% → 81.6%) but stays below the identity start at every p (by 2.1–5.6 points). Only 28 of its 54 parameters can influence ⟨Z₀⟩.
- **Takeaway.** At 6 qubits, use the circuit with fewer noisy CNOTs; the choice of start is worth at most 1–2 points, only with very few shots and high noise, and costs accuracy at 128 shots.

Method notes:

- `PauliSimulator.shifted_values` computes all 2P shifted expectation values from one backward and one forward pass; shots are exact binomial draws. Values match `default.mixed` and gradients match autograd to 6.1e-13. The exact arms reproduce the Experiment 4b test losses at epoch 20 to 4.9e-07.
- The sweep has 1,200 runs and takes about 12 minutes with 8 workers, above the 5-minute target. `--validate-only` runs the checks and times single runs without writing results.
- The epoch-by-epoch gaps and the cost of shot-limited training are computed from `exp05_metrics.json`; the script does not print them.
- Artifacts: `results/exp05_summary.png`, `exp05_metrics.json` (all runs, including test ⟨Z₀⟩), `exp05_epoch_log.csv` (36,000 rows), `exp05_init_gradients.csv`.

## Future Roadmap

Planned experiments, in priority order. **None of these scripts exist yet** (Experiments 3b, 3c, 3d, 3e, 3f, 4, 4b and 5 are done; see above). Experiments 3b, 4b and 5 show that the circuit matters more than the start, so every planned identity-vs-standard comparison below should also include the mirrored circuit with a random start. Follow the same conventions as Experiments 1–4: fixed seeds, standalone `experiment_NN_<topic>.py`, `results/expNN_*` outputs (150 dpi `Agg` PNG, JSON metrics, CSV logs), and a terminal summary table. Update this file and `README.md` after each one.

### Experiment 6 — Data re-uploading (`experiment_06_data_reuploading.py`)

Question: does re-uploading the inputs change the gradient scaling or the finite-shot advantage of identity-block initialization?

- Circuit: repeat `[AngleEmbedding(x, RY) + variational block]` L times (start L = 2 and L = 3) instead of encoding x once.
- Variational block: depth-3 `StronglyEntanglingLayers`; identity variant is the same 3 layers + adjoint 3 layers (separate tensors, equal at init) for each block, so at init the circuit is L repeated encodings (a deterministic, data-dependent output).
- Sweep: qubits 4, 8, 10, 12; standard vs. identity; 3 seeds (42, 43, 44); same make_moons split as Experiment 1.
- Readout: `logit = a⟨Z₀⟩ + b`, a = 5, b = 0, and a second arm with a = 1 (or frozen a) to separate readout saturation from the plateau.
- Log: Init Var(g) (quantum params, full train set), d⟨Z₀⟩/dθ variance, exact training (15–40 epochs) and finite-shot training at 16 / 128 / 1024 shots (same SNR metric as Experiment 3).
- Implementation: extend `ShiftSimulator` with a schedule that interleaves embedding layers and their shifted copies; validate against PennyLane backprop (limit 1e-5) before the sweep, as in Experiment 3. Four scripts already duplicate the data/circuit/simulator code; factor it into `qml_common.py` at the start of this experiment.
- Deliverables: `results/exp06_*.png/json/csv`; compare initial Var(g) vs. n, 16-shot loss/accuracy and init SNR with Experiments 2–3.
- Success signal: identity blocks keep SNR > 1 at ≤ 16 shots and close the accuracy gap to the exact control; or re-uploading changes the Var(g) slope versus n.

### Experiment 7 — Quantum phase classification (`experiment_07_quantum_phase_classification.py`)

Question: does the Experiment 3 identity-block advantage survive on a physics task with quantum-state inputs?

- Model: 1D transverse-field Ising model H = −J Σ ZᵢZᵢ₊₁ − h Σ Xᵢ (periodic boundary), n = 6–10 qubits, exact diagonalization (`scipy.linalg.eigh` or sparse `scipy.sparse.linalg.eigsh`) for ground states over h/J ∈ [0.2, 2.0]; labels: ferromagnetic (h/J < 1) vs. paramagnetic (h/J > 1). Either drop a window around the critical point h/J = 1 or report accuracy with and without it.
- Features: 2–4 scalar state features per sample (e.g. ⟨Z₀Z₁⟩, ⟨Z₀Z₂⟩, ⟨X₀⟩) so the existing angle-encoding VQC applies directly; optionally add raw computational-basis measurement samples for a shot-limited variant.
- Sweep: 8 qubits, standard vs. identity-block init, 3 seeds, 144 train / 96 test states, exact training and 16 / 128 / 1024-shot training, exact vs. finite-shot readout.
- Log: init Var(g), init SNR, final test loss, exact and finite-shot test accuracy, and error rate near the phase boundary.
- Deliverables: `results/exp07_*.png/json/csv`; figure with phase diagram/labels, loss curves and shot-noise accuracy.
- Success signal: > 90% test accuracy and finite-shot accuracy within a few points of exact readout; identity blocks reduce finite-shot degradation as in Experiment 3.

### Experiment 8 — Scaling past 20+ qubits on a 64 GB desktop PC (`experiment_08_qubit_scaling.py`)

The MacBook Air stays capped at ≤ 14 qubits. Run this experiment only on the 64 GB desktop PC, with a RAM guard.

- Memory: a statevector needs 2ⁿ complex amplitudes. With complex64 (8 bytes) that is 8.4 MB at 20 qubits, 134 MB at 24, 2.1 GB at 28, 8.6 GB at 30 and 34 GB at 32; complex128 doubles it. Backprop stores intermediate states per layer/gate, so multiply by batch size × depth.
- Implementation: move from `default.qubit` to `pennylane-lightning`'s `lightning.qubit` (C++/OpenMP) or a GPU backend if one is present; use complex64 weights/states where supported; use `diff_method="adjoint"` (constant memory in depth, expectation values only; verify support on the installed PennyLane/backend) or parameter-shift for analytic gradients; keep batches at 1–8 samples; cap workers so total RSS stays under ~48 GB.
- Milestones: n = 16, 18, 20, 22, 24, 26; log peak RSS, wall time per epoch and Init Var(g) for standard vs. identity init (a = 5, b = 0, make_moons). Record the largest n that trains 15 epochs under 30 minutes.
- Finite shots: `ShiftSimulator` is O(n_params × 2ⁿ) memory per batch, so it only helps while statevectors fit; above that, use hardware or sampling-based estimators.
- Beyond ~28–30 qubits: statevector simulation stops being practical even on 64 GB. Move to tensor-network/MPS simulators (low-entanglement circuits), Pauli-propagation methods or real quantum hardware.
- Deliverables: `results/exp08_*.png/json/csv` plus a measured memory/time table appended to this file.

### Smaller follow-ups

- Train the stuck circuits of Experiments 3c–3f longer than 15 epochs to separate slow from stuck, and repeat the 12-qubit part of Experiment 3e with more seeds.
- Repeat Experiment 3f at 12 qubits and with several data splits. Run the gate-noise experiments (4b, 5) on its datasets; `load_data` in that script builds them.
- Optimizer ablation: plain SGD (no Adam rescaling) and gradient clipping, to test whether identity blocks then help on the exact simulator as well.
- Freeze `a` or initialize `a = 1` to separate the readout-saturation contribution from the true plateau gap.
- Combined gate + readout noise: add readout flips to the Experiment 4 model and run it with the 16 / 128 shot budgets.
