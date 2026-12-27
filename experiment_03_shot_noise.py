#!/usr/bin/env python3
"""Experiment 03 - Does finite-shot noise break standard initialization?

Experiment 2 showed that standard initialization trains well despite tiny
gradients, but it used an exact simulator. Here every expectation value used
for training is estimated from a finite number of measurement shots, and
gradients come from the parameter-shift rule.

Sweep: 10 qubits, depth 6, standard vs. identity-block initialization,
shots in {1024, 128, 16} plus an exact control, 3 seeds, 15 epochs. Data
split, readout ``logit = a * <Z_0> + b`` (a0 = 5, b0 = 0), optimizer and batch
size match Experiment 2.

How shots are simulated
-----------------------
Measuring Z_0 returns +1 with probability p = (1 + <Z_0>) / 2, so an S-shot
estimate is exactly ``2 * Binomial(S, p) / S - 1``. ``ShiftSimulator`` computes
the exact <Z_0> of every parameter-shifted circuit in one pass, and the shots
are then drawn from that binomial. This has the same distribution as running
the 361 circuits per sample one by one (unshifted + 2 x 180 shifted), without
the cost. Every circuit evaluation gets its own independent shots. The script
checks the simulator against PennyLane before the sweep starts.

The exact control trains with ordinary PennyLane backprop.

Logged per run:
  * initial gradient SNR: RMS exact minibatch gradient / RMS shot noise on it,
    over the quantum parameters that can influence <Z_0> (a and b excluded),
  * final test loss (exact readout),
  * test accuracy with exact readout,
  * test accuracy with finite-shot readout (expected value over repeated
    draws), at every shot count.

Outputs (written to results/):
  exp03_shot_noise.png       4-panel figure
  exp03_metrics.json         full summary of the sweep
  exp03_epoch_log.csv        per-epoch metrics for every run
  exp03_init_gradients.csv   initial gradient signal, noise and SNR per run
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# 5 workers x 2 threads fill the 10-core M4 without oversubscribing it.
N_WORKERS = 5
THREADS_PER_WORKER = 2
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS_PER_WORKER))
os.environ.setdefault("MKL_NUM_THREADS", str(THREADS_PER_WORKER))

# urllib3 (imported through PennyLane) warns about the system LibreSSL on macOS.
warnings.filterwarnings("ignore", message=".*urllib3 v2 only supports OpenSSL.*")

import matplotlib

matplotlib.use("Agg")  # headless, write straight to results/
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
import pennylane as qml
import torch
import torch.nn.functional as F
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42  # data split seed (same split as Experiments 1 and 2)
TRAIN_SEEDS = (42, 43, 44)  # one initialization + one training run per seed
N_QUBITS = 10
DEPTH = 6
BLOCK_LAYERS = DEPTH // 2  # identity block: 3 layers + 3 inverse layers
SHOT_COUNTS = (1024, 128, 16)
EXACT = 0  # marks the exact (infinite-shot) control in job tuples and logs
INIT_CONFIGS = ("standard", "identity")
INIT_TITLES = {"standard": "Standard", "identity": "Identity block"}
EPOCHS = 15
BATCH_SIZE = 32
LEARNING_RATE = 0.05
N_SAMPLES = 240
NOISE = 0.15
TEST_FRACTION = 0.4
INIT_OUTPUT_SCALE = 5.0  # trainable scalar a in logit = a * <Z_0> + b
INIT_OUTPUT_BIAS = 0.0  # trainable scalar b
SNR_BATCHES = 4  # fixed training minibatches used to measure the initial SNR
SNR_REPEATS = 16  # independent shot-noise draws per minibatch
READOUT_REPEATS = 200  # draws averaged for finite-shot test accuracy

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def shots_label(shots: int) -> str:
    return "exact" if shots == EXACT else str(shots)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_moons():
    """Return scaled train/test tensors for the two-moons dataset."""
    X, y = make_moons(n_samples=N_SAMPLES, noise=NOISE, random_state=SEED)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_FRACTION, random_state=SEED, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    X_train = torch.from_numpy(scaler.transform(X_train).astype(np.float32))
    X_test = torch.from_numpy(scaler.transform(X_test).astype(np.float32))
    y_train = torch.from_numpy(y_train.astype(np.float32))
    y_test = torch.from_numpy(y_test.astype(np.float32))
    return X_train, y_train, X_test, y_test


def tile_features(x: torch.Tensor, n_qubits: int) -> torch.Tensor:
    """Repeat the two input features across the qubit register."""
    idx = [i % x.shape[1] for i in range(n_qubits)]
    return x[:, idx].contiguous()


# ---------------------------------------------------------------------------
# Circuits
# ---------------------------------------------------------------------------
def sample_init_weights(init: str, n_qubits: int, seed: int) -> torch.Tensor:
    """Initial weights of shape (DEPTH, n, 3), drawn as in Experiment 2.

    ``standard`` uses all 6 random layers. ``identity`` stores the first block
    in layers 0-2 and an equal copy, used by the inverse block, in layers 3-5.
    """
    gen = torch.Generator().manual_seed(seed + 1000 * n_qubits)
    weights = torch.empty(DEPTH, n_qubits, 3).uniform_(-np.pi, np.pi, generator=gen)
    if init == "identity":
        weights[BLOCK_LAYERS:] = weights[:BLOCK_LAYERS]
    return weights


def build_pennylane_circuit(init: str, n_qubits: int):
    """Exact PennyLane circuit: reference for validation, used by the control."""
    wires = range(n_qubits)

    @qml.qnode(
        qml.device("default.qubit", wires=n_qubits),
        interface="torch",
        diff_method="backprop",
    )
    def circuit(inputs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        qml.AngleEmbedding(inputs, wires=wires, rotation="Y")
        if init == "standard":
            qml.StronglyEntanglingLayers(weights, wires=wires)
        else:
            qml.StronglyEntanglingLayers(weights[:BLOCK_LAYERS], wires=wires)
            qml.adjoint(qml.StronglyEntanglingLayers)(
                weights[BLOCK_LAYERS:], wires=wires
            )
        return qml.expval(qml.PauliZ(0))

    return circuit


def rot_matrix(angles: torch.Tensor) -> torch.Tensor:
    """qml.Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi), batched."""
    phi, theta, omega = angles.unbind(-1)
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)

    def phase(x: torch.Tensor) -> torch.Tensor:
        return torch.complex(torch.cos(x), torch.sin(x))

    row0 = torch.stack(
        [phase(-(phi + omega) / 2) * c, -phase((phi - omega) / 2) * s], dim=-1
    )
    row1 = torch.stack(
        [phase(-(phi - omega) / 2) * s, phase((phi + omega) / 2) * c], dim=-1
    )
    return torch.stack([row0, row1], dim=-2)


class ShiftSimulator:
    """Exact <Z_0> for a batch of inputs and all +-pi/2 parameter shifts.

    Every shifted circuit equals the original up to the shifted gate, so the
    shared prefix is simulated once: after each rotation layer the shifted
    copies of that layer branch off the unshifted state, and all copies then
    go through the remaining layers together. States have the shape
    (circuits, samples, 2^n); wire 0 is the most significant bit.
    """

    def __init__(self, init: str, n_qubits: int):
        self.n = n_qubits
        dim = 2**n_qubits
        index = torch.arange(dim)

        def cnot_ring(cnot_range: int) -> torch.Tensor:
            """perm with new_state[k] = old_state[perm[k]] for one CNOT ring."""
            perm = index.clone()
            for control in range(n_qubits):
                target = (control + cnot_range) % n_qubits
                control_bit = (index >> (n_qubits - 1 - control)) & 1
                perm = perm[index ^ (control_bit << (n_qubits - 1 - target))]
            return perm

        n_block = DEPTH if init == "standard" else BLOCK_LAYERS
        # StronglyEntanglingLayers uses CNOT range (layer mod (n - 1)) + 1.
        self.rings = [cnot_ring(l % (n_qubits - 1) + 1) for l in range(n_block)]
        self.inverse_rings = [torch.argsort(p) for p in self.rings]
        # (weight layer, ring index, inverted?) in the order they are applied.
        self.schedule = [(l, l, False) for l in range(n_block)]
        if init == "identity":
            self.schedule += [
                (BLOCK_LAYERS + l, l, True) for l in reversed(range(BLOCK_LAYERS))
            ]
        self.z0 = 1.0 - 2.0 * ((index >> (n_qubits - 1)) & 1).float()
        self.wire_groups = [
            range(i, min(i + 4, n_qubits)) for i in range(0, n_qubits, 4)
        ]
        self.shifts = torch.zeros(3, 2, 3)  # (angle, sign, angle)
        for k in range(3):
            self.shifts[k, 0, k] = math.pi / 2
            self.shifts[k, 1, k] = -math.pi / 2

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        """AngleEmbedding with RY rotations: a product state per sample."""
        state = torch.ones(len(x), 1)
        for q in range(self.n):
            qubit = torch.stack([torch.cos(x[:, q] / 2), torch.sin(x[:, q] / 2)], -1)
            state = (state[:, :, None] * qubit[:, None, :]).flatten(1)
        return state.to(torch.complex64)[None]

    def _rotate_all(self, state: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        """Apply one 2x2 gate per wire, grouped into matrices of up to 4 wires."""
        shape = state.shape
        for group in self.wire_groups:
            matrix = gates[group[0]]
            for q in group[1:]:
                matrix = torch.kron(matrix, gates[q])
            state = torch.matmul(
                matrix,
                state.reshape(-1, 2 ** len(group), 2 ** (self.n - group[-1] - 1)),
            )
        return state.reshape(shape)

    def _branch_shifts(
        self, state: torch.Tensor, gates: torch.Tensor, shifted: torch.Tensor
    ) -> torch.Tensor:
        """Shifted copies of the layer just applied to the (1, B, dim) state."""
        copies = []
        for q in range(self.n):
            swap_gate = shifted[q].reshape(6, 2, 2) @ gates[q].conj().T
            view = state.reshape(1, -1, 2, 2 ** (self.n - q - 1))
            copies.append(
                torch.matmul(swap_gate[:, None], view).reshape(6, state.shape[1], -1)
            )
        return torch.cat(copies)

    @torch.no_grad()
    def expvals(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Exact <Z_0> per sample, shape (B,)."""
        return self._run(x, weights, with_shifts=False)[0]

    @torch.no_grad()
    def expvals_and_shifts(
        self, x: torch.Tensor, weights: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact <Z_0>, shape (B,), and shifted values, shape (P, 2, B)."""
        return self._run(x, weights, with_shifts=True)

    def _run(self, x, weights, with_shifts):
        state = self._embed(x)
        for layer, ring, inverted in self.schedule:
            gates = rot_matrix(weights[layer])
            if inverted:
                gates = gates.mH
                state = state[..., self.inverse_rings[ring]]
            state = self._rotate_all(state, gates)
            if with_shifts:
                shifted = rot_matrix(weights[layer][:, None, None, :] + self.shifts)
                if inverted:
                    shifted = shifted.mH
                state = torch.cat(
                    [state, self._branch_shifts(state[:1], gates, shifted)]
                )
            if not inverted:
                state = state[..., self.rings[ring]]
        values = (state.real**2 + state.imag**2) @ self.z0
        if not with_shifts:
            return values[0], None
        # Reorder from order of application to weight-tensor order.
        order = torch.argsort(torch.tensor([s[0] for s in self.schedule]))
        by_layer = values[1:].reshape(len(self.schedule), 3 * self.n, 2, len(x))
        return values[0], by_layer[order].reshape(-1, 2, len(x))


def sample_shots(
    expval: torch.Tensor, shots: int, gen: torch.Generator
) -> torch.Tensor:
    """S-shot estimate of <Z_0> given its exact value (unchanged if exact)."""
    if shots == EXACT:
        return expval
    p = ((1 + expval) / 2).clamp(0, 1)
    counts = torch.binomial(torch.full_like(p, float(shots)), p, generator=gen)
    return 2 * counts / shots - 1


def loss_gradient(expval, shifted, y, a, b, shots, gen):
    """Parameter-shift gradient of the mean BCE loss from S-shot estimates.

    Returns (dL/dweights flattened, dL/da, dL/db, minibatch loss estimate).
    """
    z = sample_shots(expval, shots, gen)
    shifted = sample_shots(shifted, shots, gen)
    logits = a * z + b
    residual = torch.sigmoid(logits) - y
    dz = (shifted[:, 0] - shifted[:, 1]) / 2  # parameter-shift rule, (P, B)
    grad_w = a * (dz * residual).mean(dim=1)
    loss = F.binary_cross_entropy_with_logits(logits, y)
    return grad_w, (residual * z).mean(), residual.mean(), float(loss)


# ---------------------------------------------------------------------------
# Simulator validation
# ---------------------------------------------------------------------------
def validate_simulator(X_train: torch.Tensor) -> Dict[str, Dict[str, float]]:
    """Compare <Z_0> and d<Z_0>/dweights with PennyLane backprop."""
    x = tile_features(X_train[:3], N_QUBITS)
    report = {}
    for init in INIT_CONFIGS:
        weights = sample_init_weights(init, N_QUBITS, SEED)
        # Move off the initial point so the identity block is not trivial.
        weights = weights + 0.3 * torch.randn(
            weights.shape, generator=torch.Generator().manual_seed(SEED)
        )
        reference = weights.clone().requires_grad_(True)
        z_ref = build_pennylane_circuit(init, N_QUBITS)(x, reference)
        grad_ref = torch.stack(
            [
                torch.autograd.grad(z, reference, retain_graph=True)[0].flatten()
                for z in z_ref
            ],
            dim=1,
        )
        z, shifted = ShiftSimulator(init, N_QUBITS).expvals_and_shifts(x, weights)
        grad = (shifted[:, 0] - shifted[:, 1]) / 2
        errors = {
            "max_abs_expval_error": (z - z_ref).abs().max().item(),
            "max_abs_gradient_error": float((grad - grad_ref).abs().max()),
        }
        if max(errors.values()) >= 1e-5:
            raise AssertionError(f"simulator disagrees with PennyLane: {init} {errors}")
        report[init] = errors
    return report


# ---------------------------------------------------------------------------
# Gradient signal-to-noise ratio at initialization
# ---------------------------------------------------------------------------
def find_live_parameters(sim: ShiftSimulator, X: torch.Tensor) -> torch.Tensor:
    """Mask of quantum parameters that can influence <Z_0> at all.

    Some gates in the last layers never reach the measured observable, so their
    gradient is zero for every weight setting. Shot noise on them cannot change
    the model, and counting it would understate the SNR. Generic random weights
    are used (not the initialization), so parameters whose gradient is zero
    only because the identity block cancels still count as live.
    """
    weights = torch.empty(DEPTH, sim.n, 3).uniform_(
        -np.pi, np.pi, generator=torch.Generator().manual_seed(SEED)
    )
    _, shifted = sim.expvals_and_shifts(X[:8], weights)
    return (shifted[:, 0] - shifted[:, 1]).abs().amax(dim=1) > 1e-5


def init_gradient_snr(sim, weights, X, y, shots, gen) -> Dict[str, Optional[float]]:
    """RMS exact minibatch gradient divided by RMS shot noise on it.

    Uses the first ``SNR_BATCHES`` minibatches of the training set, so both
    initializations and all shot counts see the same data. Live quantum
    parameters only. The exact control has no shot noise, so its SNR is None
    (infinite).
    """
    live = find_live_parameters(sim, X)
    a, b = torch.tensor(INIT_OUTPUT_SCALE), torch.tensor(INIT_OUTPUT_BIAS)
    signal_sq, noise_sq = [], []
    for start in range(0, SNR_BATCHES * BATCH_SIZE, BATCH_SIZE):
        yb = y[start : start + BATCH_SIZE]
        values = sim.expvals_and_shifts(X[start : start + BATCH_SIZE], weights)
        exact = loss_gradient(*values, yb, a, b, EXACT, gen)[0][live]
        signal_sq.append(float((exact**2).mean()))
        if shots != EXACT:
            for _ in range(SNR_REPEATS):
                noisy = loss_gradient(*values, yb, a, b, shots, gen)[0][live]
                noise_sq.append(float(((noisy - exact) ** 2).mean()))
    signal = math.sqrt(np.mean(signal_sq))
    noise = math.sqrt(np.mean(noise_sq)) if noise_sq else 0.0
    return {
        "n_live_params": int(live.sum()),
        "signal_rms": signal,
        "noise_rms": noise,
        "snr": signal / noise if noise > 0 else None,
    }


# ---------------------------------------------------------------------------
# Evaluation and training
# ---------------------------------------------------------------------------
def evaluate(expval, y, a, b) -> Tuple[float, float]:
    """(BCE loss, accuracy) with exact readout."""
    logits = a * expval + b
    loss = float(F.binary_cross_entropy_with_logits(logits, y))
    return loss, float(((logits > 0).float() == y).float().mean())


def finite_shot_accuracy(expval, y, a, b, shots, gen) -> float:
    """Expected accuracy when each prediction is read out with S shots."""
    z = sample_shots(expval.expand(READOUT_REPEATS, -1), shots, gen)
    return float((((a * z + b) > 0).float() == y).float().mean())


def run_single(job: Tuple[str, int, int]) -> Dict:
    """Initialize, measure the initial SNR, train and evaluate one run."""
    init, shots, seed = job
    torch.set_num_threads(THREADS_PER_WORKER)

    X_train, y_train, X_test, y_test = load_moons()
    X_train = tile_features(X_train, N_QUBITS)
    X_test = tile_features(X_test, N_QUBITS)

    # Independent shot-noise streams per run; readout draws are kept separate
    # so that evaluation never changes the training trajectory.
    train_seed, snr_seed, readout_seed = np.random.SeedSequence(
        [seed, shots, INIT_CONFIGS.index(init)]
    ).generate_state(3)
    shot_gen = torch.Generator().manual_seed(int(train_seed))
    snr_gen = torch.Generator().manual_seed(int(snr_seed))
    readout_gen = torch.Generator().manual_seed(int(readout_seed))
    shuffle_gen = torch.Generator().manual_seed(seed)

    sim = ShiftSimulator(init, N_QUBITS)
    weights = sample_init_weights(init, N_QUBITS, seed)
    a = torch.tensor(INIT_OUTPUT_SCALE)
    b = torch.tensor(INIT_OUTPUT_BIAS)
    init_gradient = init_gradient_snr(sim, weights, X_train, y_train, shots, snr_gen)
    init_test_loss, init_test_accuracy = evaluate(
        sim.expvals(X_test, weights), y_test, a, b
    )

    params = [weights, a, b]
    if shots == EXACT:
        circuit = build_pennylane_circuit(init, N_QUBITS)
        for p in params:
            p.requires_grad_(True)
    optimizer = torch.optim.Adam(params, lr=LEARNING_RATE)

    columns = (
        "epoch",
        "train_loss",  # minibatch average, as seen by the optimizer
        "test_loss",
        "test_accuracy_exact",
        "test_accuracy_shots",
        "a",
        "b",
    )
    history: Dict[str, List[float]] = {name: [] for name in columns}
    start_time = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        perm = torch.randperm(len(y_train), generator=shuffle_gen)
        running_loss = 0.0
        for start in range(0, len(y_train), BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            xb, yb = X_train[idx], y_train[idx]
            if shots == EXACT:
                optimizer.zero_grad()
                loss = F.binary_cross_entropy_with_logits(
                    a * circuit(xb, weights) + b, yb
                )
                loss.backward()
                batch_loss = loss.item()
            else:
                values = sim.expvals_and_shifts(xb, weights)
                grad_w, a.grad, b.grad, batch_loss = loss_gradient(
                    *values, yb, a, b, shots, shot_gen
                )
                weights.grad = grad_w.reshape(weights.shape)
            optimizer.step()
            running_loss += batch_loss * len(idx)

        with torch.no_grad():
            z_test = sim.expvals(X_test, weights)
            test_loss, test_accuracy = evaluate(z_test, y_test, a, b)
            shot_accuracy = finite_shot_accuracy(
                z_test, y_test, a, b, shots, readout_gen
            )
        row = (
            epoch,
            running_loss / len(y_train),
            test_loss,
            test_accuracy,
            shot_accuracy,
            a.item(),
            b.item(),
        )
        for name, value in zip(columns, row):
            history[name].append(value)

    with torch.no_grad():
        readout = {
            shots_label(s): finite_shot_accuracy(z_test, y_test, a, b, s, readout_gen)
            for s in SHOT_COUNTS
        }
    return {
        "init": init,
        "shots": shots_label(shots),
        "seed": seed,
        "init_gradient": init_gradient,
        "init_test_loss": init_test_loss,
        "init_test_accuracy_exact": init_test_accuracy,
        "final_test_loss": history["test_loss"][-1],
        "final_test_accuracy_exact": history["test_accuracy_exact"][-1],
        # Readout with the same shots as training (exact for the control).
        "final_test_accuracy_shots": history["test_accuracy_shots"][-1],
        # The same trained model read out with each finite shot count.
        "final_test_accuracy_by_readout_shots": readout,
        "history": history,
        "train_time_s": time.perf_counter() - start_time,
    }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def aggregate_runs(runs: List[Dict]) -> List[Dict]:
    """Mean and population std over seeds for every (init, shots) pair."""
    aggregates = []
    for shots in (EXACT, *SHOT_COUNTS):
        for init in INIT_CONFIGS:
            label = shots_label(shots)
            group = [r for r in runs if r["init"] == init and r["shots"] == label]
            entry = {"init": init, "shots": label, "n_seeds": len(group)}

            def add(key: str, values: Sequence[float]) -> None:
                entry[f"{key}_mean"] = float(np.mean(values))
                entry[f"{key}_std"] = float(np.std(values))

            add("signal_rms", [r["init_gradient"]["signal_rms"] for r in group])
            add("noise_rms", [r["init_gradient"]["noise_rms"] for r in group])
            if shots == EXACT:
                entry["snr_mean"] = entry["snr_std"] = None
            else:
                add("snr", [r["init_gradient"]["snr"] for r in group])
            for key in (
                "init_test_loss",
                "final_test_loss",
                "final_test_accuracy_exact",
                "final_test_accuracy_shots",
            ):
                add(key, [r[key] for r in group])
            for s in SHOT_COUNTS:
                add(
                    f"final_test_accuracy_{s}_shot_readout",
                    [r["final_test_accuracy_by_readout_shots"][str(s)] for r in group],
                )
            aggregates.append(entry)
    return aggregates


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def plot_summary(runs: List[Dict], aggregates: List[Dict], output_path: Path) -> None:
    ink, muted = "#222222", "#666666"
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.8,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    colors = {"standard": "#c0392b", "identity": "#1b9e77"}  # as in Experiment 2
    markers = {"standard": "o", "identity": "s"}
    offsets = {"standard": -0.07, "identity": 0.07}
    agg = {(e["init"], e["shots"]): e for e in aggregates}
    noisy = [str(s) for s in SHOT_COUNTS]  # most to fewest shots
    levels = ["exact", *noisy]
    fewest = noisy[-1]
    n_seeds = len(TRAIN_SEEDS)

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.6), dpi=150, constrained_layout=True)
    (ax_loss, ax_curve), (ax_snr, ax_acc) = axes

    def series(init: str, key: str, shot_labels: Sequence[str]):
        rows = [agg[(init, s)] for s in shot_labels]
        return (
            np.array([r[f"{key}_mean"] for r in rows]),
            np.array([r[f"{key}_std"] for r in rows]),
        )

    def label_shot_axis(ax, shot_labels: Sequence[str]) -> None:
        ax.set_xticks(range(len(shot_labels)))
        ax.set_xticklabels([s.capitalize() for s in shot_labels])
        ax.set_xlim(-0.4, len(shot_labels) - 0.6 + 0.15)
        ax.set_xlabel("Shots per circuit (fewer to the right)")
        ax.grid(False, axis="x")

    # (a) Final test loss vs. shots ----------------------------------------
    for init in INIT_CONFIGS:
        mean, std = series(init, "final_test_loss", levels)
        x = np.arange(len(levels)) + offsets[init]
        ax_loss.errorbar(
            x, mean, yerr=std, fmt=markers[init] + "-", color=colors[init], lw=2,
            ms=8, mec="white", mew=1.2, capsize=4, label=INIT_TITLES[init], zorder=3,
        )
        for i, level in enumerate(levels):
            points = [
                r["final_test_loss"]
                for r in runs
                if r["init"] == init and r["shots"] == level
            ]
            ax_loss.scatter(
                np.full(len(points), x[i]), points, s=14, color=colors[init],
                alpha=0.45, lw=0, zorder=2,
            )
        ax_loss.annotate(
            f"{mean[-1]:.2f}", (x[-1], mean[-1]), xytext=(10, 0),
            textcoords="offset points", va="center", color=ink, fontsize=10.5,
        )
    label_shot_axis(ax_loss, levels)
    ax_loss.set_ylim(bottom=0)
    ax_loss.set_ylabel("Final test loss (exact readout)")
    ax_loss.set_title(f"(a) Final test loss after {EPOCHS} epochs")
    ax_loss.legend(loc="upper left")

    # (b) Training curves at the fewest shots, exact control for reference --
    epochs = np.arange(1, EPOCHS + 1)
    for init in INIT_CONFIGS:
        for level, style in ((fewest, "-"), ("exact", "--")):
            curves = np.array(
                [
                    r["history"]["test_loss"]
                    for r in runs
                    if r["init"] == init and r["shots"] == level
                ]
            )
            mean, std = curves.mean(axis=0), curves.std(axis=0)
            is_noisy = level == fewest
            ax_curve.plot(
                epochs, mean, style, color=colors[init], lw=2 if is_noisy else 1.4,
                alpha=1.0 if is_noisy else 0.75, zorder=3 if is_noisy else 2,
                label=f"{INIT_TITLES[init]}, "
                + (f"{fewest} shots" if is_noisy else "exact control"),
            )
            if is_noisy:
                ax_curve.fill_between(
                    epochs, mean - std, mean + std, color=colors[init], alpha=0.14, lw=0
                )
    ax_curve.set_xlim(1, EPOCHS)
    ax_curve.set_xticks(epochs[::2])
    ax_curve.set_ylim(bottom=0)
    ax_curve.set_xlabel("Training epoch")
    ax_curve.set_ylabel("Test loss (exact readout)")
    ax_curve.set_title(f"(b) Test loss while training with {fewest} shots")
    ax_curve.legend(loc="lower left", ncol=2, fontsize=9.5)

    # (c) Initial gradient SNR ----------------------------------------------
    for init in INIT_CONFIGS:
        mean, std = series(init, "snr", noisy)
        x = np.arange(len(noisy)) + offsets[init]
        ax_snr.errorbar(
            x, mean, yerr=std, fmt=markers[init] + "-", color=colors[init], lw=2,
            ms=8, mec="white", mew=1.2, capsize=4, label=INIT_TITLES[init], zorder=3,
        )
        for xi, value in zip(x, mean):
            ax_snr.annotate(
                f"{value:.2g}", (xi, value), xytext=(10, 5),
                textcoords="offset points", color=ink, fontsize=10,
            )
    ax_snr.axhline(1.0, color=muted, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax_snr.text(
        len(noisy) - 0.5, 0.93, "SNR = 1: noise as large as the gradient",
        color=muted, fontsize=9.5, ha="right", va="top",
    )
    ax_snr.set_yscale("log")
    label_shot_axis(ax_snr, noisy)
    ax_snr.set_ylabel("Gradient SNR (log scale)")
    ax_snr.set_title("(c) Gradient signal-to-noise ratio at initialization")
    ax_snr.legend(loc="upper right")

    # (d) Accuracy with exact vs. finite-shot readout ------------------------
    for init in INIT_CONFIGS:
        for key, style, face, first in (
            ("final_test_accuracy_exact", "-", colors[init], 0),
            ("final_test_accuracy_shots", ":", "white", 1),  # noisy levels only
        ):
            mean, std = series(init, key, levels[first:])
            ax_acc.errorbar(
                np.arange(first, len(levels)) + offsets[init], 100 * mean, yerr=100 * std, fmt=markers[init] + style,
                color=colors[init], mfc=face, mec=colors[init], mew=1.6, lw=2, ms=7.5,
                capsize=3, elinewidth=1.2, zorder=3,
            )
    label_shot_axis(ax_acc, levels)
    ax_acc.set_ylabel("Final test accuracy (%)")
    ax_acc.set_title("(d) Accuracy with exact vs. finite-shot readout")
    ax_acc.legend(
        handles=[
            Line2D(
                [], [], color=colors[init], marker=markers[init], ls=style, lw=2,
                ms=7.5, mfc=face or colors[init], mec=colors[init], mew=1.6,
                label=f"{INIT_TITLES[init]}, {name}",
            )
            for init in INIT_CONFIGS
            for name, style, face in (
                ("exact readout", "-", None),
                ("readout with training shots", ":", "white"),
            )
        ],
        loc="lower left",
        fontsize=9.5,
    )

    fig.suptitle(
        f"Experiment 03 - Shot noise vs. initialization ({N_QUBITS} qubits, depth "
        f"{DEPTH}, make_moons; mean ± std over {n_seeds} seeds)",
        fontsize=13,
    )
    fig.savefig(output_path, dpi=150, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Logging / reporting
# ---------------------------------------------------------------------------
def write_epoch_log(runs: List[Dict], path: Path) -> None:
    columns = list(runs[0]["history"])
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["init", "n_qubits", "shots", "seed", *columns])
        for run in runs:
            for row in zip(*(run["history"][c] for c in columns)):
                writer.writerow(
                    [run["init"], N_QUBITS, run["shots"], run["seed"], row[0]]
                    + [f"{v:.6f}" for v in row[1:]]
                )


def write_init_gradients_log(runs: List[Dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "init", "n_qubits", "shots", "seed", "n_live_params", "signal_rms",
                "noise_rms", "snr",
            ]
        )
        for run in runs:
            g = run["init_gradient"]
            writer.writerow(
                [
                    run["init"],
                    N_QUBITS,
                    run["shots"],
                    run["seed"],
                    g["n_live_params"],
                    f"{g['signal_rms']:.6e}",
                    f"{g['noise_rms']:.6e}",
                    "inf" if g["snr"] is None else f"{g['snr']:.6f}",
                ]
            )


def print_table(headers: List[str], rows: List[List[str]]) -> None:
    widths = [max(len(row[i]) for row in [headers, *rows]) for i in range(len(headers))]
    for n, row in enumerate([headers, *rows]):
        print(
            " | ".join(
                c.ljust(w) if i == 0 else c.rjust(w)
                for i, (c, w) in enumerate(zip(row, widths))
            )
        )
        if n == 0:
            print("-+-".join("-" * w for w in widths))


def print_summary(runs: List[Dict], aggregates: List[Dict]) -> None:
    fewest = SHOT_COUNTS[-1]
    print(
        f"\nExperiment 03 summary | {N_QUBITS} qubits | depth {DEPTH} | {EPOCHS} epochs "
        f"| batch {BATCH_SIZE} | Adam lr {LEARNING_RATE} | mean ± std over "
        f"{len(TRAIN_SEEDS)} seeds\n"
    )
    print_table(
        [
            "Init", "Shots", "Init SNR", "Final test loss", "Acc (exact readout)",
            "Acc (training shots)", f"Acc ({fewest}-shot readout)",
        ],
        [
            [
                INIT_TITLES[e["init"]],
                e["shots"],
                "inf" if e["snr_mean"] is None
                else f"{e['snr_mean']:.2f} ± {e['snr_std']:.2f}",
                f"{e['final_test_loss_mean']:.3f} ± {e['final_test_loss_std']:.3f}",
            ]
            + [
                f"{e[k + '_mean']:.1%} ± {e[k + '_std']:.1%}"
                for k in (
                    "final_test_accuracy_exact",
                    "final_test_accuracy_shots",
                    f"final_test_accuracy_{fewest}_shot_readout",
                )
            ]
            for e in aggregates
        ],
    )
    print("\nPer-seed results:")
    print_table(
        [
            "Init", "Shots", "Seed", "Init SNR", "Test loss", "Acc (exact)",
            "Acc (training shots)", "Final a", "Time (s)",
        ],
        [
            [
                INIT_TITLES[r["init"]],
                r["shots"],
                str(r["seed"]),
                "inf" if r["init_gradient"]["snr"] is None
                else f"{r['init_gradient']['snr']:.2f}",
                f"{r['final_test_loss']:.3f}",
                f"{r['final_test_accuracy_exact']:.1%}",
                f"{r['final_test_accuracy_shots']:.1%}",
                f"{r['history']['a'][-1]:.2f}",
                f"{r['train_time_s']:.0f}",
            ]
            for r in runs
        ],
    )
    print(
        "\nInit SNR = RMS exact minibatch gradient / RMS shot noise on it, over the\n"
        "quantum parameters that can influence <Z0>, at initialization. Test loss\n"
        "always uses exact readout.\n"
        f"Finite-shot accuracies are averages over {READOUT_REPEATS} readout draws."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    X_train, y_train, _, y_test = load_moons()
    print(f"Loaded make_moons: {len(y_train)} train / {len(y_test)} test samples")
    validation = validate_simulator(X_train)
    worst = max(v for errors in validation.values() for v in errors.values())
    print(f"Simulator matches PennyLane (max abs error {worst:.1e}, limit 1e-5)")

    # Slow finite-shot jobs first so the pool finishes without a long tail.
    jobs = [
        (init, shots, seed)
        for shots in (*SHOT_COUNTS, EXACT)
        for seed in TRAIN_SEEDS
        for init in INIT_CONFIGS
    ]
    print(f"Running {len(jobs)} jobs with {N_WORKERS} worker processes ...", flush=True)
    runs: List[Dict] = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = [pool.submit(run_single, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), start=1):
            run = future.result()
            runs.append(run)
            print(
                f"[{done:2d}/{len(jobs)}] {run['init']:8s} shots={run['shots']:>5s} "
                f"seed {run['seed']} | test loss={run['final_test_loss']:.3f} | "
                f"acc={run['final_test_accuracy_exact']:.1%} | "
                f"{run['train_time_s']:.0f}s",
                flush=True,
            )
    wall_time = time.perf_counter() - start

    shot_order = [shots_label(s) for s in (EXACT, *SHOT_COUNTS)]
    runs.sort(
        key=lambda r: (
            shot_order.index(r["shots"]),
            INIT_CONFIGS.index(r["init"]),
            r["seed"],
        )
    )
    aggregates = aggregate_runs(runs)

    figure_path = RESULTS_DIR / "exp03_shot_noise.png"
    metrics_path = RESULTS_DIR / "exp03_metrics.json"
    epoch_log_path = RESULTS_DIR / "exp03_epoch_log.csv"
    grad_log_path = RESULTS_DIR / "exp03_init_gradients.csv"

    summary = {
        "experiment": "exp03_shot_noise",
        "config": {
            "seed": SEED,
            "train_seeds": list(TRAIN_SEEDS),
            "n_qubits": N_QUBITS,
            "depth": DEPTH,
            "block_layers": BLOCK_LAYERS,
            "n_quantum_params": 3 * N_QUBITS * DEPTH,
            "init_configs": list(INIT_CONFIGS),
            "shots": shot_order,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "optimizer": "adam",
            "learning_rate": LEARNING_RATE,
            "n_samples": N_SAMPLES,
            "noise": NOISE,
            "test_fraction": TEST_FRACTION,
            "init_output_scale": INIT_OUTPUT_SCALE,
            "init_output_bias": INIT_OUTPUT_BIAS,
            "snr_batches": SNR_BATCHES,
            "snr_repeats": SNR_REPEATS,
            "readout_repeats": READOUT_REPEATS,
            "n_workers": N_WORKERS,
            "snr_definition": (
                "RMS exact minibatch gradient / RMS shot noise on that gradient, over "
                "the quantum parameters that can influence <Z0>, at initialization "
                "(a and b excluded); null "
                "means infinite (exact control)"
            ),
            "shot_simulation": (
                "exact parameter-shifted expectation values, then binomial shot "
                "sampling; the exact control uses PennyLane backprop"
            ),
            "wall_time_s": wall_time,
        },
        "simulator_validation": validation,
        "aggregate": aggregates,
        "runs": runs,
    }
    # Save the raw results before plotting, so a plot error cannot lose a run.
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)
    write_epoch_log(runs, epoch_log_path)
    write_init_gradients_log(runs, grad_log_path)
    plot_summary(runs, aggregates, figure_path)

    print_summary(runs, aggregates)
    print(f"\nTotal wall time: {wall_time:.0f}s")
    print("Saved outputs:")
    for path in (figure_path, metrics_path, epoch_log_path, grad_log_path):
        print(f"  {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
