#!/usr/bin/env python3
"""Experiment 05 - Shot-limited training under depolarizing gate noise.

Experiment 3 found a large identity-block advantage when training with few shots,
without gate noise. Experiment 4b found that under gate noise with exact training most
of the robustness comes from the circuit, not the start. This script combines both:
finite-shot parameter-shift training on noisy circuits.

Arms (CNOT counts at 6 qubits):
  standard6         6 StronglyEntanglingLayers, uniform init   108 params, 36 CNOTs
  standard3         3 StronglyEntanglingLayers, uniform init    54 params, 18 CNOTs
  mirrored_identity 3 layers + 3 inverse layers, theta_B = theta_A
  mirrored_small    same circuit, all angles = 0.1 x the base draw (|angle| < 0.32),
                    so the circuit starts near the identity because the CNOTs cancel
  mirrored_random   same circuit, all angles uniform in [-pi, pi]
                    (mirrored arms: 108 params, 24 CNOTs, cancelling middle rings removed)

Questions fixed before the run
------------------------------
  Q1  Does the start matter?     mirrored_identity vs. mirrored_random
  Q2  Which near-identity start? mirrored_small vs. mirrored_identity
  Q3  Does the identity-block arm still beat the usual circuit? vs. standard6
Main metric: test accuracy when predictions are read out with the training shots,
compared at an equal training-shot budget. One epoch costs 144 x (2P + 1) x S shots, so
the 108-parameter arms are compared at epoch 15 and standard3 (P = 54) at epoch 30.
Epoch 30 of all arms is reported as a longer-training control. Differences are paired by
seed with uncorrected 95% t intervals; an effect counts as clear only if its interval
excludes 0.

Setup: 6 qubits, make_moons split, readout ``logit = a * <Z_0> + b`` (a = 5, b = 0), Adam
lr 0.05, batch 32, 20 seeds (42-61). Two-qubit depolarizing noise with probability p
after every CNOT and p/10 after every RY and Rot. Training shots per circuit 16, 128 or
exact; independent shots for the unshifted and all 2P shifted circuits, as in Exp. 3.

Simulator
---------
States and observables are real vectors of Pauli coefficients (as in Experiment 4b).
For each Rot gate the batch of states before it and the observable after it are reduced to
a 4x4 matrix per sample, which gives all six shifted expectation values of that gate.
Shots are then exact binomial draws. ``validate`` checks shifted values against PennyLane
``default.mixed`` and gradients against autograd before every sweep.

Usage: python experiment_05_noisy_shot_training.py [--validate-only]
Outputs in results/: exp05_summary.png, exp05_metrics.json, exp05_epoch_log.csv,
exp05_init_gradients.csv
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

N_WORKERS = min(8, os.cpu_count() or 1)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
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
TRAIN_SEEDS = tuple(range(42, 62))
N_QUBITS = 6
BLOCK_LAYERS = 3
SMALL_ANGLE_SCALE = 0.1  # fixed in advance, not tuned
NOISE_LEVELS = (0.0, 0.003, 0.01, 0.02)  # error probability per CNOT
SINGLE_QUBIT_NOISE_RATIO = 0.1
TRAIN_SHOTS = (16, 128, 0)  # 0 = exact
EPOCHS = 30
EQUAL_BUDGET_EPOCH = 15  # epoch at which 108-parameter arms are compared
BATCH_SIZE = 32
LEARNING_RATE = 0.05
INIT_OUTPUT_SCALE = 5.0
TARGET_ACCURACY = 0.85  # for "training shots needed" (readout with training shots)
SNR_DRAWS = 16
DTYPE = torch.float64  # float32 rounding noise is amplified by Adam (Experiment 4b)
VALIDATION_LIMIT = 1e-9

ARMS = ("standard6", "standard3", "mirrored_identity", "mirrored_small", "mirrored_random")
ARM_TITLES = {
    "standard6": "Standard, 6 layers",
    "standard3": "Standard, 3 layers",
    "mirrored_identity": "Mirrored, identity start",
    "mirrored_small": "Mirrored, small-angle start",
    "mirrored_random": "Mirrored, random start",
}
COMPARISONS = (
    ("mirrored_identity", "mirrored_random"),
    ("mirrored_small", "mirrored_random"),
    ("mirrored_small", "mirrored_identity"),
    ("mirrored_identity", "standard6"),
    ("mirrored_small", "standard6"),
    ("mirrored_random", "standard6"),
    ("mirrored_identity", "standard3"),
)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


# --------------------------------------------------------------------- data
def load_moons():
    """Same split and scaling as Experiments 1-4b, features tiled over the qubits."""
    X, y = make_moons(n_samples=240, noise=0.15, random_state=DATA_SEED)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=DATA_SEED, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    idx = [i % 2 for i in range(N_QUBITS)]

    def tensor(a):
        return torch.from_numpy(a.astype(np.float32)).to(DTYPE)

    return (
        tensor(scaler.transform(X_train))[:, idx],
        tensor(y_train),
        tensor(scaler.transform(X_test))[:, idx],
        tensor(y_test),
    )


# ----------------------------------------------------------------- circuits
def schedule(arm: str) -> List[Tuple[str, int, bool]]:
    """Gate schedule as (kind, index, inverse), in circuit order."""
    ops = []
    if arm.startswith("standard"):
        for layer in range(int(arm[-1])):
            ops += [("rot", layer, False), ("ring", layer, False)]
        return ops
    for layer in range(BLOCK_LAYERS):
        ops.append(("rot", layer, False))
        if layer < BLOCK_LAYERS - 1:  # the middle ring pair cancels: leave it out
            ops.append(("ring", layer, False))
    for layer in reversed(range(BLOCK_LAYERS)):
        if layer < BLOCK_LAYERS - 1:
            ops.append(("ring", layer, True))
        ops.append(("rot", BLOCK_LAYERS + layer, True))
    return ops


def ring_wires(layer: int, inverse: bool) -> List[Tuple[int, int]]:
    hop = layer % (N_QUBITS - 1) + 1  # StronglyEntanglingLayers convention
    wires = [(c, (c + hop) % N_QUBITS) for c in range(N_QUBITS)]
    return wires[::-1] if inverse else wires


def init_weights(arm: str, seed: int) -> torch.Tensor:
    """All arms share one base draw per seed (same recipe as Experiments 2-4b)."""
    gen = torch.Generator().manual_seed(seed + 1000 * N_QUBITS)
    w = torch.empty(2 * BLOCK_LAYERS, N_QUBITS, 3).uniform_(-np.pi, np.pi, generator=gen)
    if arm == "standard3":
        w = w[:3].clone()
    elif arm == "mirrored_identity":
        w[BLOCK_LAYERS:] = w[:BLOCK_LAYERS]
    elif arm == "mirrored_small":
        w = SMALL_ANGLE_SCALE * w
    return w.to(DTYPE)


# ---------------------------------------------------------------- simulator
_PAULI = np.array(
    [[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]
)


def cnot_pauli_table():
    """CNOT (a x b) CNOT = sign * (a' x b') for the 16 two-qubit Paulis."""
    cnot = np.eye(4)[[0, 1, 3, 2]]
    ops = [np.kron(a, b) for a in _PAULI for b in _PAULI]
    table = np.array([[np.trace(q @ cnot @ p @ cnot).real / 4 for p in ops] for q in ops])
    target = np.abs(table).argmax(axis=0)
    return target, table[target, np.arange(16)]


class PauliSimulator:
    """Exact noisy <Z_0> and all parameter-shifted values in the Pauli basis."""

    def __init__(self, arm: str, p: float):
        self.ops, n = schedule(arm), N_QUBITS
        q = p * SINGLE_QUBIT_NOISE_RATIO
        self.keep1 = 1 - 4 * q / 3  # factor on X, Y, Z of one qubit
        keep2 = 1 - 16 * p / 15  # factor on every non-identity two-qubit Pauli
        digits = np.array(np.unravel_index(np.arange(4**n), (4,) * n))
        target, sign = cnot_pauli_table()
        self.rings = {}
        for kind, layer, inverse in self.ops:
            if kind != "ring" or (layer, inverse) in self.rings:
                continue
            index, factor = np.arange(4**n), np.ones(4**n)
            for c, t in reversed(ring_wires(layer, inverse)):  # last gate first
                pair = 4 * digits[c] + digits[t]
                new = digits.copy()
                new[c], new[t] = target[pair] // 4, target[pair] % 4
                source = np.ravel_multi_index(new, (4,) * n)  # CNOT is an involution
                noisy = np.where(pair > 0, keep2, 1.0) * factor
                index, factor = index[source], sign[pair] * noisy[source]
            self.rings[(layer, inverse)] = (
                torch.from_numpy(index),
                torch.from_numpy(np.argsort(index)),
                torch.tensor(factor, dtype=DTYPE),
            )
        self.z0 = torch.zeros(4**n, dtype=DTYPE)
        self.z0[3 * 4 ** (n - 1)] = 1.0

    def _transfer(self, angles: torch.Tensor, inverse: bool) -> torch.Tensor:
        """Noisy Pauli transfer matrices of Rot(phi, theta, omega), shape (..., 4, 4)."""
        phi, theta, omega = angles.unbind(-1)
        if inverse:
            phi, theta, omega = -omega, -theta, -phi
        cp, sp, ct, st = phi.cos(), phi.sin(), theta.cos(), theta.sin()
        co, so = omega.cos(), omega.sin()
        o, k = torch.zeros_like(cp), self.keep1
        rows = [
            [o + 1, o, o, o],
            [o, k * (co * ct * cp - so * sp), k * (-co * ct * sp - so * cp), k * co * st],
            [o, k * (so * ct * cp + co * sp), k * (-so * ct * sp + co * cp), k * so * st],
            [o, -k * st * cp, k * st * sp, k * ct],
        ]
        return torch.stack([torch.stack(r, -1) for r in rows], -2)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Pauli expectations of the noisy RY-encoded product states, (batch, 4^n)."""
        r = torch.stack(
            [torch.ones_like(x), self.keep1 * x.sin(), torch.zeros_like(x), self.keep1 * x.cos()],
            -1,
        )
        out = r[:, 0]
        for i in range(1, N_QUBITS):
            out = (out[:, :, None] * r[:, i, None, :]).reshape(len(x), -1)
        return out

    def _backward(self, weights: torch.Tensor):
        """Z_0 evolved backwards; also returns the observable after every op."""
        o, after = self.z0, [None] * len(self.ops)
        for k in reversed(range(len(self.ops))):
            kind, idx, inverse = self.ops[k]
            after[k] = o
            if kind == "ring":
                index, _, factor = self.rings[(idx, inverse)]
                o = factor * o[index]
            else:
                # Contract the leading axis and append it: order restored after n steps.
                for m in self._transfer(weights[idx], inverse):
                    o = (o.reshape(4, -1).T @ m).reshape(-1)
        return o, after

    def observable(self, weights: torch.Tensor) -> torch.Tensor:
        return self._backward(weights)[0]

    @torch.no_grad()
    def shifted_values(self, weights: torch.Tensor, features: torch.Tensor):
        """<Z_0> (batch,) and values at +-pi/2 shifts, (batch, rows, n, 3, 2)."""
        n, batch = N_QUBITS, len(features)
        o_start, after = self._backward(weights)
        out = torch.empty((batch,) + tuple(weights.shape) + (2,), dtype=DTYPE)
        shifts = (math.pi / 2) * torch.eye(3, dtype=DTYPE)[:, None] * torch.tensor(
            [1.0, -1.0], dtype=DTYPE
        )[None, :, None]
        r = features
        for (kind, idx, inverse), obs in zip(self.ops, after):
            if kind == "ring":
                _, back, factor = self.rings[(idx, inverse)]
                r = (factor * r)[:, back]
                continue
            gates = self._transfer(weights[idx], inverse)
            shifted = self._transfer(weights[idx][:, None, None] + shifts, inverse)
            # partial[i]: observable with the gates on qubits > i already applied
            partial = [obs] * n
            for i in range(n - 1, 0, -1):
                o = partial[i].reshape(4**i, 4, -1)
                partial[i - 1] = torch.einsum("apb,pq->aqb", o, gates[i]).reshape(-1)
            for i in range(n):
                left = r.reshape(batch, 4**i, 4, -1).transpose(1, 2).reshape(batch, 4, -1)
                right = partial[i].reshape(4**i, 4, -1).transpose(0, 1).reshape(4, -1)
                reduced = left @ right.T  # (batch, input Pauli, output Pauli)
                out[:, idx, i] = torch.einsum("sqp,jepq->sje", reduced, shifted[i])
                r = (gates[i] @ left).reshape(batch, 4, 4**i, -1).transpose(1, 2).reshape(batch, -1)
        return features @ o_start, out


# --------------------------------------------------------------- validation
def pennylane_circuit(arm: str, p: float):
    """Independent gate-by-gate density-matrix reference."""
    q = p * SINGLE_QUBIT_NOISE_RATIO
    paulis = [np.kron(a, b) for a in _PAULI for b in _PAULI]
    kraus = [math.sqrt(1 - p) * paulis[0]] + [math.sqrt(p / 15) * m for m in paulis[1:]]

    @qml.qnode(qml.device("default.mixed", wires=N_QUBITS))
    def circuit(x, w):
        for i in range(N_QUBITS):
            qml.RY(x[i], wires=i)
            qml.DepolarizingChannel(q, wires=i)
        for kind, idx, inverse in schedule(arm):
            if kind == "ring":
                for wires in ring_wires(idx, inverse):
                    qml.CNOT(wires=wires)
                    qml.QubitChannel(kraus, wires=wires)
                continue
            for i in range(N_QUBITS):
                if inverse:
                    qml.adjoint(qml.Rot)(*w[idx, i], wires=i)
                else:
                    qml.Rot(*w[idx, i], wires=i)
                qml.DepolarizingChannel(q, wires=i)
        return qml.expval(qml.PauliZ(0))

    return circuit


def validate(X: torch.Tensor) -> Dict[str, Dict[str, float]]:
    """Shifted values vs. PennyLane; parameter-shift gradients vs. autograd."""
    report, rng = {}, np.random.default_rng(0)
    for arm in ARMS:
        w = init_weights(arm, 42)
        w = w + 0.3 * torch.randn(w.shape, dtype=DTYPE, generator=torch.Generator().manual_seed(0))
        sim, reference = PauliSimulator(arm, 0.02), pennylane_circuit(arm, 0.02)
        f = sim.features(X[:4])
        z, shifted = sim.shifted_values(w, f)
        err = abs(float(z[0]) - float(reference(X[0].numpy(), w.numpy())))
        for _ in range(12):  # random (parameter, sign, sample) combinations
            row, i, j, e, s = (int(rng.integers(m)) for m in (*w.shape, 2, 4))
            ws = w.numpy().copy()
            ws[row, i, j] += math.pi / 2 * (1 - 2 * e)
            err = max(err, abs(float(shifted[s, row, i, j, e]) - float(reference(X[s].numpy(), ws))))
        wg = w.clone().requires_grad_(True)
        g = torch.autograd.grad((f @ sim.observable(wg)).sum(), wg)[0]
        g_err = float((g - (shifted[..., 0] - shifted[..., 1]).sum(0) / 2).abs().max())
        report[arm] = {"max_value_error": err, "max_gradient_error": g_err}
        if max(err, g_err) >= VALIDATION_LIMIT:
            raise AssertionError(f"simulator check failed: {arm} {report[arm]}")
    return report


# ----------------------------------------------------------------- training
def sample(values: torch.Tensor, shots: int, rng) -> torch.Tensor:
    """Estimate <Z_0> values from `shots` measurements (0 = exact)."""
    if shots == 0:
        return values
    prob = np.clip((1 + values.numpy()) / 2, 0, 1)
    return torch.from_numpy(2 * rng.binomial(shots, prob) / shots - 1)


def loss_gradients(z, shifted, y, a: float, b: float):
    """BCE gradients for (weights, a, b) from (estimated) expectation values."""
    residual = torch.sigmoid(a * z + b) - y
    dz = (shifted[..., 0] - shifted[..., 1]) / 2
    g_w = a * torch.tensordot(residual, dz, dims=1) / len(y)
    return g_w, (residual * z).mean(), residual.mean()


def finite_shot_accuracy(z, y, a: float, b: float, shots: int) -> float:
    """Exact expected accuracy when each <Z_0> is estimated from `shots` shots."""
    k = np.arange(shots + 1)
    predicts_one = a * (2 * k / shots - 1) + b > 0
    prob_up = np.clip((1 + z.numpy()) / 2, 0, 1)
    p_one = stats.binom.pmf(k[None], shots, prob_up[:, None]) @ predicts_one
    return float(np.where(y.numpy() == 1, p_one, 1 - p_one).mean())


def live_mask(arm: str) -> torch.Tensor:
    """Parameters that can influence <Z_0> at all (from generic random angles)."""
    w = 2 * math.pi * torch.rand(init_weights(arm, 0).shape, dtype=DTYPE, generator=torch.Generator().manual_seed(1))
    sim = PauliSimulator(arm, 0.0)
    _, s = sim.shifted_values(w, sim.features(load_moons()[0][:16]))
    return (s[..., 0] - s[..., 1]).abs().amax(0) > 1e-10


def run_single(job: Tuple[str, float, int, int]) -> Dict:
    arm, p, shots, seed = job
    torch.set_num_threads(1)
    start = time.perf_counter()
    X_train, y_train, X_test, y_test = load_moons()
    sim = PauliSimulator(arm, p)
    f_train, f_test = sim.features(X_train), sim.features(X_test)
    w = init_weights(arm, seed)
    a = torch.tensor(INIT_OUTPUT_SCALE, dtype=DTYPE)
    b = torch.tensor(0.0, dtype=DTYPE)
    rng = np.random.default_rng([seed, shots, NOISE_LEVELS.index(p), ARMS.index(arm)])

    # Initial gradient statistics and signal-to-noise ratio on the first minibatches.
    z, s = sim.shifted_values(w, f_train)
    g = loss_gradients(z, s, y_train, float(a), 0.0)[0]
    init = {"grad_variance": float(g.var(unbiased=False)), "snr": None}
    gen = torch.Generator().manual_seed(seed)
    if shots:
        live, signal, noise = live_mask(arm), [], []
        for i in range(0, 128, BATCH_SIZE):
            sl = slice(i, i + BATCH_SIZE)
            exact = loss_gradients(z[sl], s[sl], y_train[sl], float(a), 0.0)[0][live]
            signal.append(exact.pow(2).mean())
            for _ in range(SNR_DRAWS):
                est = loss_gradients(
                    sample(z[sl], shots, rng), sample(s[sl], shots, rng), y_train[sl], float(a), 0.0
                )[0][live]
                noise.append((est - exact).pow(2).mean())
        init["snr"] = float((torch.stack(signal).mean() / torch.stack(noise).mean()).sqrt())

    optimizer = torch.optim.Adam([w, a, b], lr=LEARNING_RATE)
    history = {k: [] for k in ("test_loss", "acc_exact", "acc_16", "acc_128")}
    for _ in range(EPOCHS):
        perm = torch.randperm(len(y_train), generator=gen)
        for i in range(0, len(perm), BATCH_SIZE):
            idx = perm[i : i + BATCH_SIZE]
            z, s = sim.shifted_values(w, f_train[idx])
            w.grad, a.grad, b.grad = loss_gradients(
                sample(z, shots, rng), sample(s, shots, rng), y_train[idx], float(a), float(b)
            )
            optimizer.step()
        z_test = f_test @ sim.observable(w)
        logits = a * z_test + b
        history["test_loss"].append(float(F.binary_cross_entropy_with_logits(logits, y_test)))
        history["acc_exact"].append(float(((logits > 0) == (y_test > 0.5)).double().mean()))
        for m in (16, 128):
            history[f"acc_{m}"].append(finite_shot_accuracy(z_test, y_test, float(a), float(b), m))
    return {
        "arm": arm, "noise_p": p, "train_shots": shots, "seed": seed,
        "shots_per_epoch": len(y_train) * (2 * w.numel() + 1) * shots,
        "init": init, "history": {k: [round(v, 6) for v in h] for k, h in history.items()},
        "final_a": float(a), "final_b": float(b),
        "test_z": [round(v, 5) for v in z_test.tolist()],
        "run_time_s": time.perf_counter() - start,
    }


# --------------------------------------------------------------- statistics
def budget_epoch(arm: str) -> int:
    """standard3 has half the parameters, so it gets twice the epochs."""
    return 2 * EQUAL_BUDGET_EPOCH if arm == "standard3" else EQUAL_BUDGET_EPOCH


def readout_key(shots: int) -> str:
    return f"acc_{shots}" if shots else "acc_16"


def index_runs(runs) -> Dict:
    return {(r["arm"], r["noise_p"], r["train_shots"], r["seed"]): r for r in runs}


def values(table, arm, p, shots, key, epoch) -> np.ndarray:
    return np.array([table[(arm, p, shots, s)]["history"][key][epoch - 1] for s in TRAIN_SEEDS])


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
        for p in NOISE_LEVELS:
            for arm in ARMS:
                rows = [table[(arm, p, shots, s)] for s in TRAIN_SEEDS]
                entry = {"arm": arm, "noise_p": p, "train_shots": shots, "n_seeds": len(rows)}
                entry["init_grad_variance"] = float(np.mean([r["init"]["grad_variance"] for r in rows]))
                entry["init_snr"] = float(np.mean([r["init"]["snr"] for r in rows])) if shots else None
                for tag, epoch in (("budget", budget_epoch(arm)), ("final", EPOCHS)):
                    for key in ("test_loss", "acc_exact", "acc_16", "acc_128"):
                        v = values(table, arm, p, shots, key, epoch)
                        entry[f"{key}_{tag}_mean"], entry[f"{key}_{tag}_std"] = float(v.mean()), float(v.std())
                if shots:  # training shots until the readout accuracy first reaches the target
                    acc = np.array([r["history"][readout_key(shots)] for r in rows]) >= TARGET_ACCURACY
                    cost = np.where(acc.any(1), acc.argmax(1) + 1.0, np.inf) * rows[0]["shots_per_epoch"]
                    median = float(np.median(cost))
                    entry["shots_to_target_median"] = median if math.isfinite(median) else None
                    entry["n_reached_target"] = int(acc.any(1).sum())
                out.append(entry)
    return out


def compare(runs) -> List[Dict]:
    table, out = index_runs(runs), []
    for first, second in COMPARISONS:
        for shots in TRAIN_SHOTS:
            for p in NOISE_LEVELS:
                entry = {"first": first, "second": second, "train_shots": shots, "noise_p": p}
                for tag in ("budget", "final"):
                    e1 = budget_epoch(first) if tag == "budget" else EPOCHS
                    e2 = budget_epoch(second) if tag == "budget" else EPOCHS
                    for name, key in (("readout_acc", readout_key(shots)), ("test_loss", "test_loss")):
                        entry[f"{name}_{tag}"] = paired(
                            values(table, first, p, shots, key, e1) - values(table, second, p, shots, key, e2)
                        )
                out.append(entry)
    return out


# ------------------------------------------------------------------- figure
COLORS = {
    "standard6": "#00b894", "standard3": "#f2a600", "mirrored_identity": "#257de0",
    "mirrored_small": "#ee7fac", "mirrored_random": "#f47230",
}
MARKERS = {
    "standard6": "o", "standard3": "D", "mirrored_identity": "s",
    "mirrored_small": "v", "mirrored_random": "^",
}


def plot_summary(runs, agg, comparisons, path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
            "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y",
            "grid.color": "#e6e6e6", "legend.frameon": False, "text.color": "#222222",
        }
    )
    table, x = index_runs(runs), np.arange(len(NOISE_LEVELS))
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.6), constrained_layout=True)
    for ax, shots, tag in ((axes[0, 0], 16, "a"), (axes[0, 1], 128, "b")):
        key = readout_key(shots)
        for j, arm in enumerate(ARMS):
            rows = [e for e in agg if e["arm"] == arm and e["train_shots"] == shots]
            ax.errorbar(
                x + 0.06 * (j - 2), [100 * e[f"{key}_budget_mean"] for e in rows],
                yerr=[100 * e[f"{key}_budget_std"] for e in rows], color=COLORS[arm],
                marker=MARKERS[arm], lw=2, ms=8, mec="white", capsize=3, elinewidth=1.2,
                label=ARM_TITLES[arm],
            )
        ax.set_title(f"({tag}) Trained and read out with {shots} shots, equal shot budget")
        ax.set_ylabel("Test accuracy (%)")
    ax, p = axes[1, 0], NOISE_LEVELS[-1]
    for arm in ARMS:
        h = np.array([table[(arm, p, 16, s)]["history"]["acc_16"] for s in TRAIN_SEEDS]) * 100
        budget = table[(arm, p, 16, TRAIN_SEEDS[0])]["shots_per_epoch"] * np.arange(1, EPOCHS + 1) / 1e6
        ax.plot(budget, h.mean(0), color=COLORS[arm], lw=2, marker=MARKERS[arm], markevery=4, ms=7, mec="white")
        ax.fill_between(budget, h.mean(0) - h.std(0), h.mean(0) + h.std(0), color=COLORS[arm], alpha=0.10, lw=0)
    ax.set_title(f"(c) 16-shot training at p = {p:g}: accuracy vs. shots spent")
    ax.set_xlabel("Total training shots (millions)")
    ax.set_ylabel("Test accuracy, 16-shot readout (%)")
    ax = axes[1, 1]
    ax.axhline(0, color="#666666", lw=1)
    shown = COMPARISONS[:2] + (COMPARISONS[5],)
    for j, (first, second) in enumerate(shown):
        rows = [
            e["readout_acc_budget"] for e in comparisons
            if (e["first"], e["second"], e["train_shots"]) == (first, second, 16)
        ]
        mean = 100 * np.array([r["mean"] for r in rows])
        ci = 100 * np.array([r["ci95"] for r in rows]).T
        arm = first if second == "mirrored_random" else "standard6"
        label = (
            f"Start: {ARM_TITLES[first].split(', ')[1].replace(' start', '')} minus random (same circuit)"
            if second == "mirrored_random" else "Circuit: mirrored minus standard 6 (random starts)"
        )
        ax.errorbar(
            x + 0.12 * (j - 1), mean, yerr=[mean - ci[0], ci[1] - mean], color=COLORS[arm],
            marker=MARKERS[arm], ls="none", ms=8, mec="white", capsize=4, elinewidth=1.8, label=label,
        )
    ax.set_title("(d) 16-shot training: what each choice adds (95% CI)")
    ax.set_ylabel("Accuracy difference (points)")
    ax.legend(loc="best", fontsize=9.5)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 1]):
        ax.set_xticks(x)
        ax.set_xticklabels([f"{p:g}" for p in NOISE_LEVELS])
        ax.set_xlabel("CNOT error probability p (single-qubit gates: p/10)")
    axes[0, 0].legend(loc="best", fontsize=9.5)
    fig.suptitle(
        f"Experiment 05 - Shot-limited training under gate noise ({N_QUBITS} qubits, make_moons, "
        f"{len(TRAIN_SEEDS)} seeds; a-c: mean ± std over seeds)", fontsize=12.5,
    )
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------- main
def write_logs(runs) -> None:
    keys = ["test_loss", "acc_exact", "acc_16", "acc_128"]
    with open(RESULTS_DIR / "exp05_epoch_log.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["arm", "noise_p", "train_shots", "seed", "epoch", "total_shots"] + keys)
        for r in runs:
            for e in range(EPOCHS):
                out.writerow(
                    [r["arm"], r["noise_p"], r["train_shots"] or "exact", r["seed"], e + 1,
                     r["shots_per_epoch"] * (e + 1)] + [f"{r['history'][k][e]:.5f}" for k in keys]
                )
    with open(RESULTS_DIR / "exp05_init_gradients.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["arm", "noise_p", "train_shots", "seed", "grad_variance", "snr"])
        for r in runs:
            snr = r["init"]["snr"]
            out.writerow([r["arm"], r["noise_p"], r["train_shots"] or "exact", r["seed"],
                          f"{r['init']['grad_variance']:.6e}", "" if snr is None else f"{snr:.4f}"])


def print_summary(agg, comparisons) -> None:
    for shots in TRAIN_SHOTS:
        key = readout_key(shots)
        print(f"\nTraining shots: {shots or 'exact'} | readout: {key[4:]} shots | equal budget (108-param arms ep. {EQUAL_BUDGET_EPOCH}, standard3 ep. {EPOCHS}); [ep. {EPOCHS}]")
        for e in (e for e in agg if e["train_shots"] == shots):
            snr = f"{e['init_snr']:.2f}" if shots else "-"
            need = "-" if not shots else (
                f"{e['shots_to_target_median'] / 1e6:.2f}M ({e['n_reached_target']}/20)"
                if e["shots_to_target_median"] else f"not reached ({e['n_reached_target']}/20)")
            print(
                f"  p={e['noise_p']:<6g}{ARM_TITLES[e['arm']]:28s} SNR {snr:>5s}  loss {e['test_loss_budget_mean']:.3f}  "
                f"acc {e[key + '_budget_mean']:.1%} ± {e[key + '_budget_std']:.1%} [{e[key + '_final_mean']:.1%}]  "
                f"exact {e['acc_exact_budget_mean']:.1%}  to {TARGET_ACCURACY:.0%}: {need}"
            )
    print("\nPaired accuracy differences in points, mean [95% CI] (seeds first higher), equal budget | epoch 30")
    for e in comparisons:
        cells = []
        for tag in ("budget", "final"):
            r = e[f"readout_acc_{tag}"]
            cells.append(f"{100 * r['mean']:+5.1f} [{100 * r['ci95'][0]:+5.1f}, {100 * r['ci95'][1]:+5.1f}] ({r['n_first_higher']:2d}/20)")
        print(f"  {e['first'][9:]:9s}- {e['second']:18s}shots {e['train_shots'] or 'exact':<6} p={e['noise_p']:<6g} {' | '.join(cells)}")


def main() -> None:
    start = time.perf_counter()
    X_train, *_ = load_moons()
    report = validate(X_train)
    worst = max(v for errors in report.values() for v in errors.values())
    print(f"Simulator validated (worst error {worst:.1e}, {time.perf_counter() - start:.0f}s)", flush=True)
    if "--validate-only" in sys.argv:
        for shots in TRAIN_SHOTS:
            print(f"one run, shots {shots or 'exact'}: {run_single(('mirrored_random', 0.02, shots, 42))['run_time_s']:.1f}s")
        return
    RESULTS_DIR.mkdir(exist_ok=True)
    jobs = [(arm, p, shots, s) for arm in ARMS for p in NOISE_LEVELS for shots in TRAIN_SHOTS for s in TRAIN_SEEDS]
    runs = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        for i, future in enumerate(as_completed([pool.submit(run_single, j) for j in jobs]), 1):
            runs.append(future.result())
            if i % 200 == 0:
                print(f"[{i}/{len(jobs)}] {time.perf_counter() - start:.0f}s", flush=True)
    order = {j: i for i, j in enumerate(jobs)}
    runs.sort(key=lambda r: order[(r["arm"], r["noise_p"], r["train_shots"], r["seed"])])
    agg, comparisons = aggregate(runs), compare(runs)
    summary = {
        "experiment": "exp05_noisy_shot_training",
        "config": {
            "n_qubits": N_QUBITS, "seeds": list(TRAIN_SEEDS), "epochs": EPOCHS,
            "equal_budget_epoch": {arm: budget_epoch(arm) for arm in ARMS},
            "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "optimizer": "adam",
            "noise_levels_cnot": list(NOISE_LEVELS), "single_qubit_noise_ratio": SINGLE_QUBIT_NOISE_RATIO,
            "train_shots": [s or "exact" for s in TRAIN_SHOTS], "small_angle_scale": SMALL_ANGLE_SCALE,
            "target_accuracy": TARGET_ACCURACY, "init_a": INIT_OUTPUT_SCALE, "init_b": 0.0, "dtype": "float64",
            "live_params": {arm: int(live_mask(arm).sum()) for arm in ARMS},
            "wall_time_s": time.perf_counter() - start,
        },
        "validation": report, "aggregate": agg, "paired_comparisons": comparisons, "runs": runs,
    }
    with open(RESULTS_DIR / "exp05_metrics.json", "w") as f:
        json.dump(summary, f)
    write_logs(runs)
    plot_summary(runs, agg, comparisons, RESULTS_DIR / "exp05_summary.png")
    print_summary(agg, comparisons)
    print(f"\nWall time {time.perf_counter() - start:.0f}s; outputs in results/exp05_*")


if __name__ == "__main__":
    main()
