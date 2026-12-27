#!/usr/bin/env python3
"""Experiment 03b - Is the Experiment 3 advantage the start or the circuit?

Experiment 3 (10 qubits, no gate noise) found that with 16 training shots the
identity-block arm keeps 86.7% accuracy while the standard arm drops to 66.4%. Those arms
differ in two ways: the starting angles and the circuit (40 vs. 60 effective CNOTs). This
script adds the missing control, the same mirrored circuit with a random start.

Arms (10 qubits, 180 quantum parameters each):
  standard6         6 StronglyEntanglingLayers, uniform init           60 CNOTs
  mirrored_identity 3 layers + 3 inverse layers, theta_B = theta_A     40 CNOTs
  mirrored_small    same circuit, all angles = 0.1 x the base draw     40 CNOTs
  mirrored_random   same circuit, all angles uniform in [-pi, pi]      40 CNOTs
The two cancelling middle CNOT rings of the mirrored circuit are left out, which does not
change its output.

Fixed before the run
--------------------
Main metric: test accuracy after 15 epochs (as in Experiment 3) of 16-shot training, with
16-shot readout. Start effect: mirrored_identity - mirrored_random. Circuit effect:
mirrored_random - standard6. The two add up to the Experiment 3 gap, mirrored_identity -
standard6. Differences are paired by seed with uncorrected 95% t intervals over 20 seeds.
Epoch 30 is a longer-training control. 128 shots and exact gradients are secondary settings
with 10 seeds and 15 epochs.

Data, readout ``logit = a * <Z_0> + b`` (a = 5, b = 0), optimizer, batches, init recipe
and shot-noise random streams match Experiment 3; seeds 42-61 include its seeds 42-44.

Simulator
---------
For each rotation layer, the states after it (forward pass) are combined with the unitary
that remains after it (backward pass). A 4x4 matrix per sample and qubit then gives all six
shifted values of that gate, so no shifted circuit is simulated explicitly. Shots are
binomial draws. Every sweep first checks the simulator against PennyLane backprop.

Usage: python experiment_03b_circuit_controls.py [--validate-only]
Outputs in results/: exp03b_summary.png, exp03b_metrics.json, exp03b_epoch_log.csv,
exp03b_init_gradients.csv
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

N_WORKERS = 5  # more workers only compete for memory bandwidth
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
warnings.filterwarnings("ignore", message=".*urllib3 v2 only supports OpenSSL.*")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_SEED = 42
N_QUBITS = 10
BLOCK_LAYERS = 3
SMALL_ANGLE_SCALE = 0.1  # as in Experiment 5
TRAIN_SHOTS = (16, 128, 0)  # 0 = exact
# The main setting gets 20 seeds and a longer-training control, the others 10 seeds.
SEEDS = {16: tuple(range(42, 62)), 128: tuple(range(42, 52)), 0: tuple(range(42, 52))}
MAIN_EPOCH = 15  # training length of Experiment 3
LONG_EPOCH = 30
EPOCHS = {16: LONG_EPOCH, 128: MAIN_EPOCH, 0: MAIN_EPOCH}
BATCH_SIZE = 32
LEARNING_RATE = 0.05
INIT_OUTPUT_SCALE = 5.0
SNR_BATCHES, SNR_REPEATS = 4, 16
VALIDATION_LIMIT = 1e-5  # single precision, same limit as Experiment 3

# The first two match the arm order of Experiment 3, so they get the same shot noise.
ARMS = ("standard6", "mirrored_identity", "mirrored_small", "mirrored_random")
ARM_TITLES = {
    "standard6": "Standard, 6 layers",
    "mirrored_identity": "Mirrored, identity start",
    "mirrored_small": "Mirrored, small-angle start",
    "mirrored_random": "Mirrored, random start",
}
COMPARISONS = (
    ("mirrored_identity", "mirrored_random", "Start: identity - random"),
    ("mirrored_small", "mirrored_random", "Start: small-angle - random"),
    ("mirrored_random", "standard6", "Circuit: mirrored - standard 6"),
    ("mirrored_identity", "standard6", "Both: identity - standard 6"),
    ("mirrored_small", "mirrored_identity", "Small-angle - identity"),
)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


# --------------------------------------------------------------------- data
def load_moons():
    """Same split and scaling as Experiments 1-5, features tiled over the qubits."""
    X, y = make_moons(n_samples=240, noise=0.15, random_state=DATA_SEED)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=DATA_SEED, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    idx = [i % 2 for i in range(N_QUBITS)]

    def tensor(a):
        return torch.from_numpy(a.astype(np.float32))

    return (
        tensor(scaler.transform(X_train))[:, idx],
        tensor(y_train),
        tensor(scaler.transform(X_test))[:, idx],
        tensor(y_test),
    )


# ----------------------------------------------------------------- circuits
def schedule(arm: str) -> List[Tuple[str, int, bool]]:
    """Gate schedule as (kind, index, inverse), in circuit order."""
    if arm == "standard6":
        return [op for l in range(6) for op in (("rot", l, False), ("ring", l, False))]
    ops = []
    for layer in range(BLOCK_LAYERS):
        ops.append(("rot", layer, False))
        if layer < BLOCK_LAYERS - 1:
            ops.append(("ring", layer, False))
    for layer in reversed(range(BLOCK_LAYERS)):
        if layer < BLOCK_LAYERS - 1:
            ops.append(("ring", layer, True))
        ops.append(("rot", BLOCK_LAYERS + layer, True))
    return ops


def init_weights(arm: str, seed: int) -> torch.Tensor:
    """One shared base draw per seed, identical to Experiment 3."""
    gen = torch.Generator().manual_seed(seed + 1000 * N_QUBITS)
    w = torch.empty(2 * BLOCK_LAYERS, N_QUBITS, 3).uniform_(-np.pi, np.pi, generator=gen)
    if arm == "mirrored_identity":
        w[BLOCK_LAYERS:] = w[:BLOCK_LAYERS]
    elif arm == "mirrored_small":
        w = SMALL_ANGLE_SCALE * w
    return w


def rot_matrix(angles: torch.Tensor) -> torch.Tensor:
    """qml.Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi), batched."""
    phi, theta, omega = angles.unbind(-1)
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)

    def phase(x):
        return torch.complex(torch.cos(x), torch.sin(x))

    row0 = torch.stack([phase(-(phi + omega) / 2) * c, -phase((phi - omega) / 2) * s], -1)
    row1 = torch.stack([phase(-(phi - omega) / 2) * s, phase((phi + omega) / 2) * c], -1)
    return torch.stack([row0, row1], -2)


# ---------------------------------------------------------------- simulator
class TwoSidedSimulator:
    """Exact <Z_0> and all +-pi/2 parameter-shifted values for a batch of inputs."""

    def __init__(self, arm: str):
        self.ops, n = schedule(arm), N_QUBITS
        index = torch.arange(2**n)
        self.rings = {}
        for kind, layer, _ in self.ops:
            if kind == "ring" and (layer, False) not in self.rings:
                hop, perm = layer % (n - 1) + 1, index.clone()
                for control in range(n):  # new_state[k] = old_state[perm[k]]
                    bit = (index >> (n - 1 - control)) & 1
                    perm = perm[index ^ (bit << (n - 1 - (control + hop) % n))]
                self.rings[(layer, False)] = perm
                self.rings[(layer, True)] = torch.argsort(perm)
        self.groups = [range(i, min(i + 4, n)) for i in range(0, n, 4)]
        masks = 2 ** (n - 1 - torch.arange(n))[:, None]
        self.flip = index ^ masks  # (n, 2^n): X on each wire
        self.sign = 1.0 - 2.0 * ((index & masks) > 0).float()[:, None]  # Z on each wire
        self.shifts = (math.pi / 2) * torch.eye(3)[:, None] * torch.tensor([1.0, -1.0])[None, :, None]

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        state = torch.ones(len(x), 1)
        for q in range(N_QUBITS):
            qubit = torch.stack([torch.cos(x[:, q] / 2), torch.sin(x[:, q] / 2)], -1)
            state = (state[:, :, None] * qubit[:, None, :]).flatten(1)
        return state.to(torch.complex64)

    def _rotate_all(self, state: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        """Apply one 2x2 gate per wire to the last axis of a (rows, 2^n) tensor."""
        shape, state = state.shape, state.T
        for group in self.groups:
            matrix = gates[group[0]]
            for q in group[1:]:
                matrix = torch.kron(matrix, gates[q])
            # Contract the leading axis and append it: (wires, rows) ends as (rows, wires).
            # Plain 2D products, because batched complex products are slow on the CPU.
            state = state.reshape(2 ** len(group), -1).T @ matrix.T
        return state.reshape(shape)

    def _gates(self, angles: torch.Tensor, inverse: bool) -> torch.Tensor:
        g = rot_matrix(angles)
        return g.mH if inverse else g

    @torch.no_grad()
    def expvals(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return self._forward(x, weights)[0]

    def _forward(self, x, weights):
        state, after = self._embed(x), []
        for kind, idx, inverse in self.ops:
            if kind == "ring":
                state = state[:, self.rings[(idx, inverse)]]
            else:
                state = self._rotate_all(state, self._gates(weights[idx], inverse))
            after.append(state)
        p = state.real**2 + state.imag**2
        half = p.shape[1] // 2  # wire 0 is the most significant bit
        return p[:, :half].sum(1) - p[:, half:].sum(1), after

    @torch.no_grad()
    def expvals_and_shifts(self, x: torch.Tensor, weights: torch.Tensor):
        """<Z_0>, shape (B,), and shifted values, shape (P, 2, B)."""
        n, batch, half = N_QUBITS, len(x), 2 ** (N_QUBITS - 1)
        z, after = self._forward(x, weights)
        out = torch.empty(tuple(weights.shape) + (2, batch))
        # rest: rows <k| (remaining unitary) for the outcomes with wire 0 = 0, so that
        # <Z_0> = 2 |rest psi|^2 - 1
        rest = torch.eye(2 * half, dtype=torch.complex64)[:half]
        for (kind, idx, inverse), state in zip(reversed(self.ops), reversed(after)):
            if kind == "ring":
                rest = rest[:, self.rings[(idx, not inverse)]]
                continue
            gates = self._gates(weights[idx], inverse)
            shifted = self._gates(weights[idx][:, None, None] + self.shifts, inverse)
            swap = shifted @ gates.mH[:, None, None]  # (n, 3, 2, 2, 2), replaces the gate
            # Write swap in the basis (I, X, Z, ZX); one large product gives the basis
            # states of every qubit and sample after the remaining circuit.
            s00, s01, s10, s11 = swap.reshape(n, 6, 4).unbind(-1)
            coef = torch.stack([s00 + s11, s01 + s10, s00 - s11, s01 - s10], -1) / 2
            x_state = state[:, self.flip].transpose(0, 1)  # (n, batch, 2^n)
            basis = torch.stack([x_state, self.sign * state, self.sign * x_state], 2)
            moved = (basis.reshape(-1, 2 * half) @ rest.T).reshape(n, batch, 3, half)
            first = (state @ rest.T)[None, :, None].expand(n, -1, -1, -1)
            v = torch.cat([first, moved], 2).reshape(n * batch, 4, half)
            v = torch.cat([v.real, v.imag], 1)
            g = v @ v.mT  # real Gram matrix, (n * batch, 8, 8)
            gram_re = (g[:, :4, :4] + g[:, 4:, 4:]).reshape(n, batch, 16)
            gram_im = (g[:, :4, 4:] - g[:, 4:, :4]).reshape(n, batch, 16)
            pairs = (coef.conj()[..., :, None] * coef[..., None, :]).reshape(n, 6, 16)
            norm = pairs.real @ gram_re.mT - pairs.imag @ gram_im.mT  # (n, 6, batch)
            out[idx] = (2 * norm - 1).reshape(n, 3, 2, batch)
            rest = self._rotate_all(rest, gates.mT)
        return z, out.reshape(-1, 2, batch)


# --------------------------------------------------------------- validation
def validate(X: torch.Tensor) -> Dict[str, Dict[str, float]]:
    """<Z_0>, gradients and shifted values vs. an independent PennyLane circuit."""
    report, wires, rng = {}, range(N_QUBITS), np.random.default_rng(0)
    for arm in ARMS:

        @qml.qnode(qml.device("default.qubit", wires=N_QUBITS), interface="torch", diff_method="backprop")
        def circuit(x, w):
            qml.AngleEmbedding(x, wires=wires, rotation="Y")
            if arm == "standard6":
                qml.StronglyEntanglingLayers(w, wires=wires)
            else:  # full template including the cancelling middle rings, as in Exp. 3
                qml.StronglyEntanglingLayers(w[:BLOCK_LAYERS], wires=wires)
                qml.adjoint(qml.StronglyEntanglingLayers)(w[BLOCK_LAYERS:], wires=wires)
            return qml.expval(qml.PauliZ(0))

        w = init_weights(arm, 42)
        w = w + 0.3 * torch.randn(w.shape, generator=torch.Generator().manual_seed(42))
        z, shifted = TwoSidedSimulator(arm).expvals_and_shifts(X[:3], w)
        ref = w.clone().requires_grad_(True)
        z_ref = circuit(X[:3], ref)
        g_ref = torch.autograd.grad(z_ref.sum(), ref)[0].flatten()
        g_err = float((g_ref - (shifted[:, 0] - shifted[:, 1]).sum(1) / 2).abs().max())
        err = float((z - z_ref).detach().abs().max())
        for _ in range(12):
            k, sign = int(rng.integers(w.numel())), int(rng.integers(2))
            ws = w.clone().flatten()
            ws[k] += math.pi / 2 * (1 - 2 * sign)
            err = max(err, float((circuit(X[:3], ws.reshape(w.shape)) - shifted[k, sign]).abs().max()))
        report[arm] = {"max_value_error": err, "max_gradient_error": g_err}
        if max(err, g_err) >= VALIDATION_LIMIT:
            raise AssertionError(f"simulator check failed: {arm} {report[arm]}")
    return report


# ----------------------------------------------------------------- training
def sample_shots(expval: torch.Tensor, shots: int, gen) -> torch.Tensor:
    """S-shot estimate of <Z_0> given its exact value (unchanged if exact)."""
    if shots == 0:
        return expval
    p = ((1 + expval) / 2).clamp(0, 1)
    return 2 * torch.binomial(torch.full_like(p, float(shots)), p, generator=gen) / shots - 1


def loss_gradient(expval, shifted, y, a, b, shots, gen):
    """Parameter-shift BCE gradient (weights flattened, a, b) from S-shot estimates."""
    z = sample_shots(expval, shots, gen)
    shifted = sample_shots(shifted, shots, gen)
    residual = torch.sigmoid(a * z + b) - y
    dz = (shifted[:, 0] - shifted[:, 1]) / 2
    return a * (dz * residual).mean(1), (residual * z).mean(), residual.mean()


def finite_shot_accuracy(z, y, a: float, b: float, shots: int) -> float:
    """Exact expected accuracy when each <Z_0> is estimated from `shots` shots."""
    k = np.arange(shots + 1)
    predicts_one = a * (2 * k / shots - 1) + b > 0
    p = np.clip((1 + z.numpy().astype(float)) / 2, 0, 1)
    p_one = stats.binom.pmf(k[None], shots, p[:, None]) @ predicts_one
    return float(np.where(y.numpy() == 1, p_one, 1 - p_one).mean())


def live_mask(sim: TwoSidedSimulator, X: torch.Tensor) -> torch.Tensor:
    """Parameters that can influence <Z_0> at all (generic angles, as in Exp. 3)."""
    w = torch.empty(2 * BLOCK_LAYERS, N_QUBITS, 3).uniform_(
        -np.pi, np.pi, generator=torch.Generator().manual_seed(42)
    )
    _, s = sim.expvals_and_shifts(X[:8], w)
    return (s[:, 0] - s[:, 1]).abs().amax(1) > 1e-5


def run_single(job: Tuple[str, int, int]) -> Dict:
    arm, shots, seed = job
    torch.set_num_threads(1)
    start = time.perf_counter()
    X_train, y_train, X_test, y_test = load_moons()
    sim, w = TwoSidedSimulator(arm), init_weights(arm, seed)
    a, b = torch.tensor(INIT_OUTPUT_SCALE), torch.tensor(0.0)
    train_seed, snr_seed, _ = np.random.SeedSequence([seed, shots, ARMS.index(arm)]).generate_state(3)
    shot_gen = torch.Generator().manual_seed(int(train_seed))
    snr_gen = torch.Generator().manual_seed(int(snr_seed))
    shuffle_gen = torch.Generator().manual_seed(seed)

    live, signal, noise = live_mask(sim, X_train), [], []
    for i in range(0, SNR_BATCHES * BATCH_SIZE, BATCH_SIZE):
        yb, v = y_train[i : i + BATCH_SIZE], sim.expvals_and_shifts(X_train[i : i + BATCH_SIZE], w)
        exact = loss_gradient(*v, yb, a, b, 0, None)[0][live]
        signal.append(float((exact**2).mean()))
        for _ in range(SNR_REPEATS if shots else 0):
            noisy = loss_gradient(*v, yb, a, b, shots, snr_gen)[0][live]
            noise.append(float(((noisy - exact) ** 2).mean()))
    init = {
        "n_live_params": int(live.sum()),
        "signal_rms": math.sqrt(np.mean(signal)),
        "snr": math.sqrt(np.mean(signal) / np.mean(noise)) if shots else None,
    }

    optimizer = torch.optim.Adam([w, a, b], lr=LEARNING_RATE)
    # In single precision, dead parameters carry rounding noise that Adam would amplify
    # in exact training (Experiment 4b); they cannot influence <Z_0>, so they are masked.
    mask = live if shots == 0 else torch.ones_like(live)
    history = {k: [] for k in ("test_loss", "acc_exact", "acc_16", "acc_128")}
    for _ in range(EPOCHS[shots]):
        perm = torch.randperm(len(y_train), generator=shuffle_gen)
        for i in range(0, len(perm), BATCH_SIZE):
            idx = perm[i : i + BATCH_SIZE]
            v = sim.expvals_and_shifts(X_train[idx], w)
            g, a.grad, b.grad = loss_gradient(*v, y_train[idx], a, b, shots, shot_gen)
            w.grad = (g * mask).reshape(w.shape)
            optimizer.step()
        z = sim.expvals(X_test, w)
        logits = a * z + b
        history["test_loss"].append(float(F.binary_cross_entropy_with_logits(logits, y_test)))
        history["acc_exact"].append(float(((logits > 0) == (y_test > 0.5)).double().mean()))
        for m in (16, 128):
            history[f"acc_{m}"].append(finite_shot_accuracy(z, y_test, float(a), float(b), m))
    return {
        "arm": arm, "train_shots": shots, "seed": seed, "init": init,
        "history": {k: [round(v, 6) for v in h] for k, h in history.items()},
        "final_a": float(a), "final_b": float(b),
        "test_z": [round(v, 5) for v in z.tolist()],
        "run_time_s": time.perf_counter() - start,
    }


# --------------------------------------------------------------- statistics
def report_epochs(shots: int) -> Tuple[int, ...]:
    return tuple(dict.fromkeys((MAIN_EPOCH, EPOCHS[shots])))


def readout_key(shots: int) -> str:
    return f"acc_{shots}" if shots else "acc_16"


def index_runs(runs) -> Dict:
    return {(r["arm"], r["train_shots"], r["seed"]): r for r in runs}


def values(table, arm, shots, key, epoch) -> np.ndarray:
    return np.array([table[(arm, shots, s)]["history"][key][epoch - 1] for s in SEEDS[shots]])


def paired(d: np.ndarray) -> Dict:
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    return {
        "mean": float(d.mean()),
        "ci95": [float(d.mean() - half), float(d.mean() + half)],
        "n_first_higher": int((d > 1e-12).sum()),
    }


def aggregate(runs) -> List[Dict]:
    table, out = index_runs(runs), []
    for shots in TRAIN_SHOTS:
        for arm in ARMS:
            rows = [table[(arm, shots, s)] for s in SEEDS[shots]]
            entry = {"arm": arm, "train_shots": shots, "n_seeds": len(rows)}
            entry["n_live_params"] = rows[0]["init"]["n_live_params"]
            entry["init_signal_rms"] = float(np.mean([r["init"]["signal_rms"] for r in rows]))
            entry["init_snr"] = float(np.mean([r["init"]["snr"] for r in rows])) if shots else None
            for epoch in report_epochs(shots):
                for key in ("test_loss", "acc_exact", "acc_16", "acc_128"):
                    v = values(table, arm, shots, key, epoch)
                    entry[f"{key}_ep{epoch}_mean"] = float(v.mean())
                    entry[f"{key}_ep{epoch}_std"] = float(v.std())
            out.append(entry)
    return out


def compare(runs) -> List[Dict]:
    table, out = index_runs(runs), []
    for first, second, label in COMPARISONS:
        for shots in TRAIN_SHOTS:
            entry = {"first": first, "second": second, "label": label, "train_shots": shots}
            for epoch in report_epochs(shots):
                for name, key in (("readout_acc", readout_key(shots)), ("test_loss", "test_loss")):
                    entry[f"{name}_ep{epoch}"] = paired(
                        values(table, first, shots, key, epoch) - values(table, second, shots, key, epoch)
                    )
            out.append(entry)
    return out


# ------------------------------------------------------------------- figure
COLORS = {
    "standard6": "#00b894", "mirrored_identity": "#257de0",
    "mirrored_small": "#ee7fac", "mirrored_random": "#f47230",
}
MARKERS = {"standard6": "o", "mirrored_identity": "s", "mirrored_small": "v", "mirrored_random": "^"}
SETTINGS = {16: "16 shots", 128: "128 shots", 0: "exact gradients,\n16-shot readout"}


def plot_summary(runs, comparisons, path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
            "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y",
            "grid.color": "#e6e6e6", "legend.frameon": False, "text.color": "#222222",
        }
    )
    table, epochs, x = index_runs(runs), np.arange(1, EPOCHS[16] + 1), np.arange(len(TRAIN_SHOTS))
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.6), constrained_layout=True)
    for ax, key, scale, title, ylabel in (
        (axes[0, 0], "acc_16", 100, "(a) 16-shot training, 16-shot readout", "Test accuracy (%)"),
        (axes[0, 1], "test_loss", 1, "(b) 16-shot training, test loss (exact readout)", "Test loss"),
    ):
        for arm in ARMS:
            h = scale * np.array([table[(arm, 16, s)]["history"][key] for s in SEEDS[16]])
            ax.plot(epochs, h.mean(0), color=COLORS[arm], lw=2, marker=MARKERS[arm], markevery=4, ms=7, mec="white", label=ARM_TITLES[arm])
            ax.fill_between(epochs, h.mean(0) - h.std(0), h.mean(0) + h.std(0), color=COLORS[arm], alpha=0.10, lw=0)
        ax.axvline(MAIN_EPOCH, color="#888888", lw=1, ls=":")
        ax.set_title(title)
        ax.set_xlabel(f"Epoch (dotted line: epoch {MAIN_EPOCH}, main comparison)")
        ax.set_ylabel(ylabel)
    axes[0, 0].legend(loc="lower right", fontsize=9.5)
    ax = axes[1, 0]
    for j, arm in enumerate(ARMS):
        for i, shots in enumerate(TRAIN_SHOTS):
            v = 100 * values(table, arm, shots, readout_key(shots), MAIN_EPOCH)
            pos = i + 0.18 * (j - 1.5)
            ax.scatter(np.full(len(v), pos), v, color=COLORS[arm], s=14, alpha=0.45, lw=0)
            ax.plot([pos - 0.07, pos + 0.07], [v.mean()] * 2, color=COLORS[arm], lw=3)
    ax.set_title(f"(c) Accuracy at epoch {MAIN_EPOCH}, one dot per seed (bar: mean)")
    ax.set_ylabel("Test accuracy (%)")
    ax = axes[1, 1]
    ax.axhline(0, color="#666666", lw=1)
    for j, ((first, second, label), arm) in enumerate(
        zip(COMPARISONS[:3], ("mirrored_identity", "mirrored_small", "standard6"))
    ):
        rows = [e[f"readout_acc_ep{MAIN_EPOCH}"] for e in comparisons if e["label"] == label]
        mean = 100 * np.array([r["mean"] for r in rows])
        ci = 100 * np.array([r["ci95"] for r in rows]).T
        ax.errorbar(
            x + 0.14 * (j - 1), mean, yerr=[mean - ci[0], ci[1] - mean], color=COLORS[arm],
            marker=MARKERS[arm], ls="none", ms=8, mec="white", capsize=4, elinewidth=1.8,
            label=label.replace(" - ", " minus "),
        )
    ax.set_title(f"(d) What each choice adds at epoch {MAIN_EPOCH} (paired, 95% CI)")
    ax.set_ylabel("Accuracy difference (points)")
    ax.legend(loc="best", fontsize=9.5)
    for ax in axes[1]:
        ax.set_xticks(x)
        ax.set_xticklabels([SETTINGS[s] for s in TRAIN_SHOTS])
        ax.set_xlabel("Training shots per circuit (same shots for readout)")
    fig.suptitle(
        f"Experiment 03b - Start vs. circuit in few-shot training ({N_QUBITS} qubits, no gate noise, "
        f"{len(SEEDS[16])} seeds at 16 shots, {len(SEEDS[128])} otherwise; a, b: mean ± std)", fontsize=12.5,
    )
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------- main
def write_logs(runs) -> None:
    keys = ["test_loss", "acc_exact", "acc_16", "acc_128"]
    with open(RESULTS_DIR / "exp03b_epoch_log.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["arm", "train_shots", "seed", "epoch"] + keys)
        for r in runs:
            for e in range(len(r["history"]["test_loss"])):
                out.writerow([r["arm"], r["train_shots"] or "exact", r["seed"], e + 1]
                             + [f"{r['history'][k][e]:.5f}" for k in keys])
    with open(RESULTS_DIR / "exp03b_init_gradients.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["arm", "train_shots", "seed", "n_live_params", "signal_rms", "snr"])
        for r in runs:
            g = r["init"]
            out.writerow([r["arm"], r["train_shots"] or "exact", r["seed"], g["n_live_params"],
                          f"{g['signal_rms']:.6e}", "" if g["snr"] is None else f"{g['snr']:.4f}"])


def print_summary(agg, comparisons) -> None:
    print(f"\nEpoch {MAIN_EPOCH} [epoch {LONG_EPOCH}]; readout with the training shots (exact: 16 shots)")
    for e in agg:
        key = readout_key(e["train_shots"])
        cells = [f"{e[f'{key}_ep{t}_mean']:.1%} ± {e[f'{key}_ep{t}_std']:.1%}" for t in report_epochs(e["train_shots"])]
        loss = [f"{e[f'test_loss_ep{t}_mean']:.3f}" for t in report_epochs(e["train_shots"])]
        snr = f"{e['init_snr']:.2f}" if e["init_snr"] else "-"
        print(f"  shots {e['train_shots'] or 'exact':<6}{ARM_TITLES[e['arm']]:28s} SNR {snr:>5s}  "
              f"acc {' | '.join(cells)}  loss {' | '.join(loss)}  exact readout {e[f'acc_exact_ep{MAIN_EPOCH}_mean']:.1%}")
    print(f"\nPaired differences, mean [95% CI] (seeds first higher), epoch {MAIN_EPOCH} | {LONG_EPOCH}")
    for e in comparisons:
        for name, unit in (("readout_acc", 100), ("test_loss", 1)):
            cells = []
            for t in report_epochs(e["train_shots"]):
                r = e[f"{name}_ep{t}"]
                f = "+.1f" if unit == 100 else "+.3f"
                cells.append(f"{unit * r['mean']:{f}} [{unit * r['ci95'][0]:{f}}, {unit * r['ci95'][1]:{f}}] ({r['n_first_higher']}/{len(SEEDS[e['train_shots']])})")
            print(f"  {e['label']:32s} shots {e['train_shots'] or 'exact':<6} {name:12s} {' | '.join(cells)}")


def main() -> None:
    start = time.perf_counter()
    X_train, *_ = load_moons()
    report = validate(X_train)
    worst = max(v for errors in report.values() for v in errors.values())
    print(f"Simulator validated (worst error {worst:.1e}, {time.perf_counter() - start:.0f}s)", flush=True)
    if "--validate-only" in sys.argv:
        return
    RESULTS_DIR.mkdir(exist_ok=True)
    jobs = [(arm, shots, s) for shots in TRAIN_SHOTS for s in SEEDS[shots] for arm in ARMS]
    runs = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        for i, future in enumerate(as_completed([pool.submit(run_single, j) for j in jobs]), 1):
            runs.append(future.result())
            if i % 40 == 0:
                print(f"[{i}/{len(jobs)}] {time.perf_counter() - start:.0f}s", flush=True)
    order = {j: i for i, j in enumerate(jobs)}
    runs.sort(key=lambda r: order[(r["arm"], r["train_shots"], r["seed"])])
    agg, comparisons = aggregate(runs), compare(runs)
    summary = {
        "experiment": "exp03b_circuit_controls",
        "config": {
            "n_qubits": N_QUBITS, "seeds": {s or "exact": list(v) for s, v in SEEDS.items()},
            "epochs": {s or "exact": v for s, v in EPOCHS.items()}, "main_epoch": MAIN_EPOCH,
            "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "optimizer": "adam",
            "train_shots": [s or "exact" for s in TRAIN_SHOTS], "small_angle_scale": SMALL_ANGLE_SCALE,
            "init_a": INIT_OUTPUT_SCALE, "init_b": 0.0, "dtype": "complex64",
            "wall_time_s": time.perf_counter() - start,
        },
        "validation": report, "aggregate": agg, "paired_comparisons": comparisons, "runs": runs,
    }
    with open(RESULTS_DIR / "exp03b_metrics.json", "w") as f:
        json.dump(summary, f)
    write_logs(runs)
    plot_summary(runs, comparisons, RESULTS_DIR / "exp03b_summary.png")
    print_summary(agg, comparisons)
    print(f"\nWall time {time.perf_counter() - start:.0f}s; outputs in results/exp03b_*")


if __name__ == "__main__":
    main()
