#!/usr/bin/env python3
"""Experiment 04b - Initialization vs. circuit structure under depolarizing gate noise.

Follow-up to Experiment 4, which compared two different circuits. Four arms:

  standard6         6 StronglyEntanglingLayers, uniform init   108 params, 36 CNOTs
  standard3         3 StronglyEntanglingLayers, uniform init    54 params, 18 CNOTs
  mirrored_identity 3 layers + 3 inverse layers, theta_B = theta_A at init
                                                               108 params, 24 CNOTs
  mirrored_random   same circuit as mirrored_identity, theta_A and theta_B drawn
                    independently                              108 params, 24 CNOTs

In both mirrored arms the two adjacent middle CNOT rings are removed. They cancel
for all parameter values, so removing them changes nothing without noise.

Primary comparisons, paired by seed:
  mirrored_identity - mirrored_random   effect of the initialization alone
  mirrored_identity - standard3         are the extra gates worth their noise?
Secondary: mirrored_random - standard6  effect of the circuit structure alone
A control repeats p = 0 and p = 0.02 with 60 instead of 20 epochs.

Setup: 6 qubits, make_moons split, readout ``logit = a * <Z_0> + b`` (a = 5, b = 0),
Adam lr 0.05, batch 32 and 20 epochs as in Experiment 4, but 10 seeds (42-51).
Noise: two-qubit depolarizing with probability p after every CNOT and single-qubit
depolarizing with probability p/10 after every RY and Rot, p in {0, 0.003, 0.01, 0.02}.

Training uses exact gradients. Limited shots are applied to the readout of the test
predictions only, so this script does NOT test finite-shot training under gate noise.
Accuracy with S shots is the exact expected accuracy (binomial sum, no sampling).

Simulator
---------
<Z_0> is evolved backwards through the circuit (Heisenberg picture) as a real vector
of 4^6 Pauli coefficients. In this basis depolarizing noise is a diagonal factor, a
CNOT is a signed permutation and a Rot gate is a 3x3 rotation on one axis. The evolved
observable does not depend on the input, so each optimizer step needs one evolution
instead of one density matrix per sample. ``validate`` checks values and gradients
against PennyLane ``default.mixed`` before every sweep (limit 1e-6).

Usage: python experiment_04b_circuit_controls.py [--validate-only]
Outputs in results/: exp04b_summary.png, exp04b_metrics.json (includes final weights
and test <Z_0> values), exp04b_epoch_log.csv, exp04b_init_gradients.csv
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
TRAIN_SEEDS = tuple(range(42, 52))
N_QUBITS = 6
BLOCK_LAYERS = 3
NOISE_LEVELS = (0.0, 0.003, 0.01, 0.02)  # error probability per CNOT
SINGLE_QUBIT_NOISE_RATIO = 0.1  # single-qubit gates use p * ratio
EPOCHS = 20
LONG_EPOCHS = 60  # control: does the result depend on stopping at 20 epochs?
LONG_NOISE_LEVELS = (0.0, 0.02)
BATCH_SIZE = 32
LEARNING_RATE = 0.05
INIT_OUTPUT_SCALE = 5.0
READOUT_SHOTS = (128, 16)
VALIDATION_LIMIT = 1e-6
# float64, not float32: about a third of the identity-start gradients are exactly zero.
# In float32 they carry ~1e-8 rounding noise, which Adam amplifies into real parameter
# updates (final test loss shifts by up to ~0.01). In float64 this does not happen.
DTYPE = torch.float64

ARMS = ("standard6", "standard3", "mirrored_identity", "mirrored_random")
ARM_TITLES = {
    "standard6": "Standard, 6 layers",
    "standard3": "Standard, 3 layers",
    "mirrored_identity": "Mirrored 3+3, identity start",
    "mirrored_random": "Mirrored 3+3, random start",
}
COMPARISONS = (
    ("mirrored_identity", "mirrored_random"),
    ("mirrored_identity", "standard3"),
    ("mirrored_identity", "standard6"),
    ("mirrored_random", "standard6"),
)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


# --------------------------------------------------------------------- data
def load_moons():
    """Same split and scaling as Experiments 1-4, features tiled over the qubits."""
    X, y = make_moons(n_samples=240, noise=0.15, random_state=DATA_SEED)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=DATA_SEED, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    idx = [i % 2 for i in range(N_QUBITS)]

    def tensor(a):
        # Rounded to float32 first so the inputs equal those of Experiments 1-4.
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
    if arm.startswith("standard"):
        ops = []
        for layer in range(int(arm[-1])):
            ops += [("rot", layer, False), ("ring", layer, False)]
        return ops
    ops = []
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


def n_cnots(arm: str) -> int:
    return N_QUBITS * sum(kind == "ring" for kind, _, _ in schedule(arm))


def init_weights(arm: str, seed: int) -> torch.Tensor:
    """All arms share one base draw per seed (same recipe as Experiments 2-4)."""
    gen = torch.Generator().manual_seed(seed + 1000 * N_QUBITS)
    w = torch.empty(2 * BLOCK_LAYERS, N_QUBITS, 3).uniform_(-np.pi, np.pi, generator=gen)
    if arm == "standard3":
        w = w[:3].clone()
    elif arm == "mirrored_identity":
        w[BLOCK_LAYERS:] = w[:BLOCK_LAYERS]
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
    """Exact noisy <Z_0> from the Heisenberg-evolved Pauli coefficients."""

    def __init__(self, arm: str, p: float, dtype=DTYPE):
        self.ops, self.dtype, n = schedule(arm), dtype, N_QUBITS
        q = p * SINGLE_QUBIT_NOISE_RATIO
        self.keep1 = 1 - 4 * q / 3  # factor on X, Y, Z of one qubit
        keep2 = 1 - 16 * p / 15  # factor on every non-identity two-qubit Pauli
        digits = np.array(np.unravel_index(np.arange(4**n), (4,) * n))
        target, sign = cnot_pauli_table()
        self.rings = {}
        for kind, layer, inverse in self.ops:
            if kind != "ring" or (layer, inverse) in self.rings:
                continue
            # Compose noise + CNOT for the ring, last gate first.
            index, factor = np.arange(4**n), np.ones(4**n)
            for c, t in reversed(ring_wires(layer, inverse)):
                pair = 4 * digits[c] + digits[t]
                new = digits.copy()
                new[c], new[t] = target[pair] // 4, target[pair] % 4
                source = np.ravel_multi_index(new, (4,) * n)  # CNOT is an involution
                noisy = np.where(pair > 0, keep2, 1.0) * factor
                index, factor = index[source], sign[pair] * noisy[source]
            self.rings[(layer, inverse)] = (
                torch.from_numpy(index),
                torch.tensor(factor, dtype=dtype),
            )
        self.z0 = torch.zeros(4**n, dtype=dtype)
        self.z0[3 * 4 ** (n - 1)] = 1.0

    def _transfer(self, angles: torch.Tensor, inverse: bool) -> torch.Tensor:
        """Noisy 4x4 Pauli transfer matrices of Rot on all qubits, shape (n, 4, 4)."""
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

    def observable(self, weights: torch.Tensor) -> torch.Tensor:
        """Pauli coefficients of Z_0 evolved back to just after the encoding."""
        o = self.z0
        for kind, idx, inverse in reversed(self.ops):
            if kind == "ring":
                index, factor = self.rings[(idx, inverse)]
                o = factor * o[index]
            else:
                # Each step contracts the leading qubit axis and appends it at the
                # end, so the qubit order is restored after n steps.
                for m in self._transfer(weights[idx], inverse):
                    o = (o.reshape(4, -1).T @ m).reshape(-1)
        return o

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Pauli expectations of the noisy RY-encoded product states, (batch, 4^n)."""
        x = x.to(self.dtype)
        r = torch.stack(
            [torch.ones_like(x), self.keep1 * x.sin(), torch.zeros_like(x), self.keep1 * x.cos()],
            -1,
        )
        out = r[:, 0]
        for i in range(1, N_QUBITS):
            out = (out[:, :, None] * r[:, i, None, :]).reshape(len(x), -1)
        return out


# --------------------------------------------------------------- validation
def pennylane_circuit(arm: str, p: float):
    """Independent gate-by-gate density-matrix reference."""
    dev = qml.device("default.mixed", wires=N_QUBITS)
    q = p * SINGLE_QUBIT_NOISE_RATIO
    paulis = [np.kron(a, b) for a in _PAULI for b in _PAULI]
    kraus = [math.sqrt(1 - p) * paulis[0]] + [math.sqrt(p / 15) * m for m in paulis[1:]]
    kraus = [torch.tensor(k, dtype=torch.complex128) for k in kraus]

    @qml.qnode(dev, interface="torch", diff_method="backprop")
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


def reference_template(arm: str):
    """Noiseless PennyLane template; keeps the middle ring pair in mirrored arms."""

    @qml.qnode(qml.device("default.qubit", wires=N_QUBITS), interface="torch")
    def circuit(x, w):
        wires = range(N_QUBITS)
        qml.AngleEmbedding(x, wires=wires, rotation="Y")
        if arm.startswith("standard"):
            qml.StronglyEntanglingLayers(w, wires=wires)
        else:
            qml.StronglyEntanglingLayers(w[:BLOCK_LAYERS], wires=wires)
            qml.adjoint(qml.StronglyEntanglingLayers)(w[BLOCK_LAYERS:], wires=wires)
        return qml.expval(qml.PauliZ(0))

    return circuit


def validate(X: torch.Tensor) -> Dict[str, Dict[str, float]]:
    """Compare values and gradients with PennyLane away from the initial point."""
    report = {}
    for arm in ARMS:
        w0 = init_weights(arm, 42)
        w0 = w0 + 0.3 * torch.randn(w0.shape, dtype=DTYPE, generator=torch.Generator().manual_seed(0))
        errors = {}
        for name, p, make in (
            ("default_mixed_p0.02", 0.02, lambda: pennylane_circuit(arm, 0.02)),
            ("template_p0", 0.0, lambda: reference_template(arm)),
        ):
            sim, reference = PauliSimulator(arm, p), make()
            value_err = grad_err = 0.0
            for x in X[:2]:
                w = w0.clone().requires_grad_(True)
                z = sim.features(x[None])[0] @ sim.observable(w)
                g = torch.autograd.grad(z, w)[0]
                wr = w0.clone().requires_grad_(True)
                zr = reference(x, wr)
                gr = torch.autograd.grad(zr, wr)[0]
                value_err = max(value_err, float((z - zr).detach().abs()))
                grad_err = max(grad_err, float((g - gr).abs().max()))
            errors[f"{name}_value"], errors[f"{name}_grad"] = value_err, grad_err
        if max(errors.values()) >= VALIDATION_LIMIT:
            raise AssertionError(f"simulator disagrees with PennyLane: {arm} {errors}")
        report[arm] = errors
    sim = PauliSimulator("mirrored_identity", 0.0)
    for seed in TRAIN_SEEDS:
        z = sim.features(X) @ sim.observable(init_weights("mirrored_identity", seed))
        dev = float((z - X[:, 0].cos()).abs().max())
        if dev >= VALIDATION_LIMIT:
            raise AssertionError(f"identity start is not exact at p = 0: {dev}")
    return report


# ----------------------------------------------------------------- training
def finite_shot_accuracy(z, y, a: float, b: float, shots: int) -> float:
    """Exact expected accuracy when each <Z_0> is estimated from `shots` shots."""
    k = np.arange(shots + 1)
    predicts_one = a * (2 * k / shots - 1) + b > 0
    prob_up = np.clip((1 + np.asarray(z, dtype=np.float64)) / 2, 0, 1)
    p_one = stats.binom.pmf(k[None], shots, prob_up[:, None]) @ predicts_one
    return float(np.where(np.asarray(y) == 1, p_one, 1 - p_one).mean())


def run_single(job: Tuple) -> Dict:
    """Train and evaluate one (arm, noise_p, seed[, epochs]) run."""
    arm, p, seed = job[:3]
    epochs = job[3] if len(job) > 3 else EPOCHS
    torch.set_num_threads(1)
    start = time.perf_counter()
    X_train, y_train, X_test, y_test = load_moons()
    sim = PauliSimulator(arm, p)
    f_train, f_test = sim.features(X_train), sim.features(X_test)
    w = init_weights(arm, seed).requires_grad_(True)
    a = torch.tensor(INIT_OUTPUT_SCALE, dtype=DTYPE, requires_grad=True)
    b = torch.tensor(0.0, dtype=DTYPE, requires_grad=True)

    z = f_train @ sim.observable(w)
    loss = F.binary_cross_entropy_with_logits(a * z + b, y_train)
    g = torch.autograd.grad(loss, w, retain_graph=True)[0]
    g_out = torch.autograd.grad(z.mean(), w)[0]
    init = {
        "loss": float(loss.detach()),
        "grad_variance": float(g.var(unbiased=False)),
        "output_grad_variance": float(g_out.var(unbiased=False)),
        "output_rms": float(z.detach().pow(2).mean().sqrt()),
    }

    optimizer = torch.optim.Adam([w, a, b], lr=LEARNING_RATE)
    gen = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(1, epochs + 1):
        perm, running = torch.randperm(len(y_train), generator=gen), 0.0
        for i in range(0, len(perm), BATCH_SIZE):
            idx = perm[i : i + BATCH_SIZE]
            optimizer.zero_grad()
            logits = a * (f_train[idx] @ sim.observable(w)) + b
            loss = F.binary_cross_entropy_with_logits(logits, y_train[idx])
            loss.backward()
            optimizer.step()
            running += float(loss.detach()) * len(idx)
        with torch.no_grad():
            z_test = f_test @ sim.observable(w)
            logits = a * z_test + b
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": running / len(perm),
                    "test_loss": float(F.binary_cross_entropy_with_logits(logits, y_test)),
                    "test_accuracy": float(((logits > 0) == (y_test > 0.5)).double().mean()),
                }
            )
    fa, fb = float(a.detach()), float(b.detach())
    result = {
        "arm": arm,
        "noise_p": p,
        "seed": seed,
        "epochs": epochs,
        "init": init,
        "final_test_loss": history[-1]["test_loss"],
        "acc_exact": history[-1]["test_accuracy"],
        "final_a": fa,
        "final_b": fb,
        "history": history,
        "final_weights": w.detach().tolist(),
        "test_z": z_test.tolist(),
        "run_time_s": time.perf_counter() - start,
    }
    for shots in READOUT_SHOTS:
        result[f"acc_{shots}"] = finite_shot_accuracy(z_test, y_test, fa, fb, shots)
    return result


# --------------------------------------------------------------- statistics
METRICS = ("final_test_loss", "acc_exact", "acc_128", "acc_16")


def select(runs, arm, p, key):
    rows = sorted((r for r in runs if r["arm"] == arm and r["noise_p"] == p), key=lambda r: r["seed"])
    return np.array([r["init"][key] if key in r["init"] else r[key] for r in rows])


def aggregate(runs, noise_levels=NOISE_LEVELS) -> List[Dict]:
    out = []
    for p in noise_levels:
        for arm in ARMS:
            entry = {"arm": arm, "noise_p": p, "n_seeds": len(TRAIN_SEEDS)}
            for key in METRICS + ("grad_variance", "output_grad_variance", "output_rms", "final_a"):
                v = select(runs, arm, p, key)
                entry[f"{key}_mean"], entry[f"{key}_std"] = float(v.mean()), float(v.std())
            out.append(entry)
    return out


def compare(runs, noise_levels=NOISE_LEVELS) -> List[Dict]:
    """Paired differences by seed with uncorrected 95% t intervals."""
    out = []
    for first, second in COMPARISONS:
        for p in noise_levels:
            entry = {"first": first, "second": second, "noise_p": p}
            for key in METRICS:
                d = select(runs, first, p, key) - select(runs, second, p, key)
                half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
                entry[key] = {
                    "mean": float(d.mean()),
                    "ci95": [float(d.mean() - half), float(d.mean() + half)],
                    "n_first_higher": int((d > 0).sum()),
                    "n_ties": int((d == 0).sum()),
                }
            out.append(entry)
    return out


# ------------------------------------------------------------------- figure
COLORS = {
    "standard6": "#00b894",
    "standard3": "#f2a600",
    "mirrored_identity": "#257de0",
    "mirrored_random": "#f47230",
}
MARKERS = {"standard6": "o", "standard3": "D", "mirrored_identity": "s", "mirrored_random": "^"}


def plot_summary(agg, comparisons, path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#e6e6e6",
            "legend.frameon": False,
            "text.color": "#222222",
        }
    )
    x = np.arange(len(NOISE_LEVELS))
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.4), constrained_layout=True)
    for ax, key, scale, label, title in (
        (axes[0, 0], "final_test_loss", 1, "Final test loss", "(a) Final test loss, exact readout"),
        (axes[0, 1], "acc_16", 100, "Test accuracy (%)", "(b) Test accuracy with 16-shot readout"),
    ):
        for j, arm in enumerate(ARMS):
            rows = [e for e in agg if e["arm"] == arm]
            ax.errorbar(
                x + 0.07 * (j - 1.5),
                [scale * e[f"{key}_mean"] for e in rows],
                yerr=[scale * e[f"{key}_std"] for e in rows],
                color=COLORS[arm], marker=MARKERS[arm], lw=2, ms=8, mec="white",
                capsize=3, elinewidth=1.2, label=ARM_TITLES[arm],
            )
        ax.set_ylabel(label)
        ax.set_title(title)
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].legend(loc="best")
    for ax, key, scale, label, title in (
        (axes[1, 0], "final_test_loss", 1, "Test loss difference",
         "(c) Loss, identity start minus other arm (< 0: identity better)"),
        (axes[1, 1], "acc_16", 100, "Accuracy difference (points)",
         "(d) 16-shot accuracy, identity start minus other arm (> 0: identity better)"),
    ):
        ax.axhline(0, color="#666666", lw=1)
        for j, (first, second) in enumerate(COMPARISONS[:3]):  # identity start only
            rows = [e[key] for e in comparisons if (e["first"], e["second"]) == (first, second)]
            mean = scale * np.array([r["mean"] for r in rows])
            ci = scale * np.array([r["ci95"] for r in rows]).T
            ax.errorbar(
                x + 0.12 * (j - 1), mean, yerr=[mean - ci[0], ci[1] - mean],
                color=COLORS[second], marker=MARKERS[second], ls="none", ms=8, mec="white",
                capsize=4, elinewidth=1.8, label=f"vs. {ARM_TITLES[second]}",
            )
        ax.set_ylabel(label)
        ax.set_title(title, fontsize=10.5)
    axes[1, 0].set_ylim(-0.085, 0.115)
    axes[1, 0].legend(loc="upper right")
    for ax in axes.flat:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{p:g}" for p in NOISE_LEVELS])
        ax.set_xlabel("CNOT error probability p (single-qubit gates: p/10)")
    fig.suptitle(
        f"Experiment 04b - Initialization vs. circuit structure ({N_QUBITS} qubits, make_moons, "
        f"{len(TRAIN_SEEDS)} seeds)\n(a, b) mean ± std over seeds; (c, d) paired mean difference with 95% CI",
        fontsize=12.5,
    )
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------- main
def write_logs(runs) -> None:
    with open(RESULTS_DIR / "exp04b_epoch_log.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["arm", "noise_p", "seed", "epoch", "train_loss", "test_loss", "test_accuracy"])
        for r in runs:
            for h in r["history"]:
                out.writerow(
                    [r["arm"], r["noise_p"], r["seed"], h["epoch"]]
                    + [f"{h[k]:.6f}" for k in ("train_loss", "test_loss", "test_accuracy")]
                )
    with open(RESULTS_DIR / "exp04b_init_gradients.csv", "w", newline="") as f:
        out = csv.writer(f)
        keys = ["loss", "grad_variance", "output_grad_variance", "output_rms"]
        out.writerow(["arm", "noise_p", "seed"] + keys)
        for r in runs:
            out.writerow([r["arm"], r["noise_p"], r["seed"]] + [f"{r['init'][k]:.6e}" for k in keys])


def print_summary(agg, comparisons) -> None:
    print(f"\n{'Arm':30s} {'p':>6s} {'Var(g)':>9s} {'test loss':>14s} {'exact':>7s} {'128':>7s} {'16 shots':>13s}")
    for e in agg:
        print(
            f"{ARM_TITLES[e['arm']]:30s} {e['noise_p']:6g} {e['grad_variance_mean']:9.2e} "
            f"{e['final_test_loss_mean']:.3f} ± {e['final_test_loss_std']:.3f}  "
            f"{e['acc_exact_mean']:6.1%} {e['acc_128_mean']:6.1%}  {e['acc_16_mean']:.1%} ± {e['acc_16_std']:.1%}"
        )
    print("\nPaired differences, mean [95% CI] (seeds where the first arm is higher)")
    for e in comparisons:
        loss, acc = e["final_test_loss"], e["acc_16"]
        print(
            f"{e['first']} - {e['second']:16s} p={e['noise_p']:<6g} "
            f"loss {loss['mean']:+.3f} [{loss['ci95'][0]:+.3f}, {loss['ci95'][1]:+.3f}] ({loss['n_first_higher']}/10)  "
            f"16-shot acc {100 * acc['mean']:+.1f} [{100 * acc['ci95'][0]:+.1f}, {100 * acc['ci95'][1]:+.1f}] pts ({acc['n_first_higher']}/10)"
        )


def main() -> None:
    start = time.perf_counter()
    X_train, *_ = load_moons()
    report = validate(X_train)
    worst = max(v for errors in report.values() for v in errors.values())
    print(f"Simulator validated against PennyLane (worst error {worst:.1e}, {time.perf_counter() - start:.0f}s)", flush=True)
    if "--validate-only" in sys.argv:
        return
    RESULTS_DIR.mkdir(exist_ok=True)
    jobs = [(arm, p, seed, EPOCHS) for arm in ARMS for p in NOISE_LEVELS for seed in TRAIN_SEEDS]
    jobs += [(arm, p, s, LONG_EPOCHS) for arm in ARMS for p in LONG_NOISE_LEVELS for s in TRAIN_SEEDS]
    runs = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        for i, future in enumerate(as_completed([pool.submit(run_single, j) for j in jobs]), 1):
            runs.append(future.result())
            if i % 40 == 0:
                print(f"[{i}/{len(jobs)}] {time.perf_counter() - start:.0f}s", flush=True)
    runs.sort(key=lambda r: (NOISE_LEVELS.index(r["noise_p"]), ARMS.index(r["arm"]), r["seed"]))
    long_runs = [r for r in runs if r["epochs"] == LONG_EPOCHS]
    runs = [r for r in runs if r["epochs"] == EPOCHS]
    agg, comparisons = aggregate(runs), compare(runs)
    long_agg = aggregate(long_runs, LONG_NOISE_LEVELS)
    long_comparisons = compare(long_runs, LONG_NOISE_LEVELS)
    summary = {
        "experiment": "exp04b_circuit_controls",
        "config": {
            "n_qubits": N_QUBITS, "seeds": list(TRAIN_SEEDS), "epochs": EPOCHS,
            "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "optimizer": "adam",
            "noise_levels_cnot": list(NOISE_LEVELS),
            "single_qubit_noise_ratio": SINGLE_QUBIT_NOISE_RATIO,
            "init_a": INIT_OUTPUT_SCALE, "init_b": 0.0, "readout_shots": list(READOUT_SHOTS),
            "training_gradients": "exact", "dtype": "float64",
            "arms": {arm: {"n_cnots": n_cnots(arm), "n_params": init_weights(arm, 0).numel()} for arm in ARMS},
            "wall_time_s": time.perf_counter() - start,
        },
        "validation": report,
        "aggregate": agg,
        "paired_comparisons": comparisons,
        "long_training_control": {
            "epochs": LONG_EPOCHS,
            "aggregate": long_agg,
            "paired_comparisons": long_comparisons,
        },
        "runs": runs,
    }
    with open(RESULTS_DIR / "exp04b_metrics.json", "w") as f:
        json.dump(summary, f)
    write_logs(runs)
    plot_summary(agg, comparisons, RESULTS_DIR / "exp04b_summary.png")
    print_summary(agg, comparisons)
    print(f"\n=== Control: {LONG_EPOCHS} epochs ===")
    print_summary(long_agg, long_comparisons)
    print(f"\nWall time {time.perf_counter() - start:.0f}s; outputs in results/exp04b_*")


if __name__ == "__main__":
    main()
