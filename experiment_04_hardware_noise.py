#!/usr/bin/env python3
"""Experiment 04 - How does depolarizing gate noise affect standard and identity-block init?

Experiment 3 found that identity-block initialization beats standard initialization
when measurement shots are scarce (16 shots). Here both circuits have 6 layers and
the same number of noisy gates. With noiseless gates the inverse block cancels the
forward block at initialization. With noisy gates the noise of both blocks remains.

Scope: gradients and readout are exact (no finite shots), so this script does not
test whether the finite-shot advantage from Experiment 3 survives gate noise. The
two middle CNOT rings of the identity circuit cancel for all parameter values but
still add noise, so the arms differ in circuit structure, not only in initialization.

This script compares both circuits with a density-matrix simulation:

  * Simulator: PennyLane ``default.mixed`` at 6 qubits (64 x 64 density matrix).
  * Noise model: single-qubit depolarizing noise after every single-qubit gate
    (RY encoding and every Rot gate in every layer) and two-qubit depolarizing
    noise after every CNOT. For probability p a non-identity Pauli error is
    applied: X/Y/Z each with probability p/3 on one qubit, and the 15
    non-identity two-qubit Paulis each with probability p/15 on two qubits.
    p is swept over {0.0, 0.005, 0.01, 0.02}. The same noise channels are used
    for standard init (depth 6) and identity-block init (3 layers + 3 inverse
    layers); both circuits have 78 gates and therefore the same number of noise
    channels per evaluation.
  * Model: readout ``logit = a * <Z_0> + b`` with a = 5, b = 0, trained jointly
    with the quantum weights by Adam (lr 0.05, batch 32) for 20 epochs on the
    same make_moons split as Experiments 1-3 (144 train / 96 test).
  * Seeds: 42, 43, 44; one initialization and one training run per seed, using
    the same weight-draw recipe as Experiments 2-3.
  * Logged per run: Init Var(g) of the quantum parameters (a and b excluded)
    on the full training set, the output-gradient variance d<Z_0>/dtheta, the
    initial deviation of identity circuits from cos(x_0), and final test loss
    and accuracy (exact density-matrix readout). Test metrics are evaluated at
    epochs 1, 5, 10, 15 and 20 to keep the sweep fast.

Timing
------
``default.mixed`` runs one sample at a time with Python overhead, so it is far
slower than the statevector simulator. On the MacBook Air M4 (10 cores), one
training epoch (5 batches of 32) takes about 4.2 s at p = 0 and about 8.7 s at
p > 0; a 96-sample test pass takes about 1.4 s at p = 0 and 3.4 s at p > 0.
Run ``python experiment_04_hardware_noise.py --timing-check`` to time one epoch
of each configuration before launching the full 24-run sweep. The device is
created with complex64 density matrices and float32 readout (validated against
complex128 in the script; see ``setup_validation`` in the metrics JSON).

Outputs (written to results/):
  exp04_hardware_noise.png   4-panel figure
  exp04_metrics.json         full summary of the sweep
  exp04_epoch_log.csv        per-epoch training log for every run
  exp04_init_gradients.csv   initial gradient statistics for every run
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
from typing import Dict, List, Optional, Sequence, Tuple

# One thread per worker; 10 workers fill the 10-core M4.
THREADS_PER_WORKER = 1
N_WORKERS = min(10, os.cpu_count() or 1)
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS_PER_WORKER))
os.environ.setdefault("MKL_NUM_THREADS", str(THREADS_PER_WORKER))

# urllib3 (imported through PennyLane) warns about the system LibreSSL on macOS.
warnings.filterwarnings("ignore", message=".*urllib3 v2 only supports OpenSSL.*")

import matplotlib

matplotlib.use("Agg")  # headless, write straight to results/
import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
import torch
import torch.nn.functional as F
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42  # data split seed (same split as Experiments 1-3)
TRAIN_SEEDS = (42, 43, 44)  # one initialization + one training run per seed
N_QUBITS = 6  # density matrix is 2^6 x 2^6
DEPTH = 6
BLOCK_LAYERS = DEPTH // 2  # identity block: 3 layers + 3 inverse layers
NOISE_LEVELS = (0.0, 0.005, 0.01, 0.02)  # single-gate error probability p
INIT_CONFIGS = ("standard", "identity")
INIT_TITLES = {"standard": "Standard init", "identity": "Identity block"}
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.05
N_SAMPLES = 240
NOISE = 0.15
TEST_FRACTION = 0.4
INIT_OUTPUT_SCALE = 5.0  # trainable scalar a in logit = a * <Z_0> + b
INIT_OUTPUT_BIAS = 0.0  # trainable scalar b
TEST_EVAL_EPOCHS = (1, 5, 10, 15, 20)  # epochs where test metrics are evaluated
IDENTITY_CHECK_SAMPLES = 64  # training samples used for the cos(x_0) self-check
assert TEST_EVAL_EPOCHS[-1] == EPOCHS, "the last epoch must be evaluated"
C_DTYPE = np.complex64  # density-matrix dtype (validated against complex128)
R_DTYPE = np.float32

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

# Two-qubit Pauli basis, used to build the exact two-qubit depolarizing channel.
_I2 = np.eye(2, dtype=complex)
_PAULIS = [
    _I2,
    np.array([[0, 1], [1, 0]], dtype=complex),  # X
    np.array([[0, -1j], [1j, 0]], dtype=complex),  # Y
    np.array([[1, 0], [0, -1]], dtype=complex),  # Z
]


def noise_label(p: float) -> str:
    return f"{p:g}"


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
    """Initial weights of shape (DEPTH, n, 3), drawn as in Experiments 2-3.

    ``standard`` uses all 6 random layers. ``identity`` stores the first block
    in layers 0-2 and an equal copy, used by the inverse block, in layers 3-5.
    """
    gen = torch.Generator().manual_seed(seed + 1000 * n_qubits)
    weights = torch.empty(DEPTH, n_qubits, 3).uniform_(-np.pi, np.pi, generator=gen)
    if init == "identity":
        weights[BLOCK_LAYERS:] = weights[:BLOCK_LAYERS]
    return weights


def two_qubit_depolarizing_kraus(p: float) -> List[torch.Tensor]:
    """Kraus operators of the two-qubit depolarizing channel.

    With probability 1 - p the state is unchanged; with probability p one of
    the 15 non-identity two-qubit Pauli operators is applied (p/15 each).
    PennyLane 0.38's DepolarizingChannel accepts only one wire, so the
    two-qubit channel is passed as an explicit QubitChannel.
    """
    paulis = [np.kron(a, b) for a in _PAULIS for b in _PAULIS]
    kraus = [math.sqrt(1.0 - p) * paulis[0]]
    kraus += [math.sqrt(p / 15.0) * op for op in paulis[1:]]
    # complex128 for the trace-preserving check; the device casts to C_DTYPE.
    return [torch.tensor(k, dtype=torch.complex128) for k in kraus]


def build_noisy_circuit(
    init: str,
    n_qubits: int,
    noise_p: float,
    c_dtype: np.dtype = C_DTYPE,
    r_dtype: np.dtype = R_DTYPE,
):
    """Density-matrix circuit with depolarizing noise after every gate.

    Standard init: AngleEmbedding(RY) + 6 layers of Rot + CNOT ring.
    Identity init: encoding + 3 layers (w_A) + adjoint of 3 layers (w_B).
    The adjoint block reverses the layer order, the CNOT order inside each
    layer and the rotation angles (Rot(-omega, -theta, -phi)). The same noise
    channel follows every gate in both blocks, so at p > 0 the inverse layers
    cannot undo the decoherence of the forward layers.
    """
    dev = qml.device("default.mixed", wires=n_qubits, c_dtype=c_dtype, r_dtype=r_dtype)
    kraus2 = two_qubit_depolarizing_kraus(noise_p) if noise_p > 0 else None
    noisy = noise_p > 0

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        for i in range(n_qubits):
            qml.RY(inputs[:, i], wires=i)
            if noisy:
                qml.DepolarizingChannel(noise_p, wires=i)

        def cnot_ring(layer: int, reverse: bool = False) -> None:
            cnot_range = layer % (n_qubits - 1) + 1
            control_order = reversed(range(n_qubits)) if reverse else range(n_qubits)
            for control in control_order:
                target = (control + cnot_range) % n_qubits
                qml.CNOT(wires=[control, target])
                if noisy:
                    qml.QubitChannel(kraus2, wires=[control, target])

        if init == "standard":
            for layer in range(DEPTH):
                for i in range(n_qubits):
                    phi, theta, omega = weights[layer, i]
                    qml.Rot(phi, theta, omega, wires=i)
                    if noisy:
                        qml.DepolarizingChannel(noise_p, wires=i)
                cnot_ring(layer)
        else:
            # Forward block: layers 0..2 with weights[0..2].
            for layer in range(BLOCK_LAYERS):
                for i in range(n_qubits):
                    phi, theta, omega = weights[layer, i]
                    qml.Rot(phi, theta, omega, wires=i)
                    if noisy:
                        qml.DepolarizingChannel(noise_p, wires=i)
                cnot_ring(layer)
            # Inverse block: layers 2..0 with weights[3..5], inverted gates.
            for layer in reversed(range(BLOCK_LAYERS)):
                cnot_ring(layer, reverse=True)
                for i in range(n_qubits):
                    phi, theta, omega = weights[BLOCK_LAYERS + layer, i]
                    qml.Rot(-omega, -theta, -phi, wires=i)
                    if noisy:
                        qml.DepolarizingChannel(noise_p, wires=i)

        return qml.expval(qml.PauliZ(0))

    return circuit


def build_reference_circuit(init: str, n_qubits: int):
    """Noiseless statevector template circuit, used only for validation."""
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


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def value_and_grads(
    circuit, x: torch.Tensor, weights: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-sample <Z_0> values and their gradients w.r.t. ``weights``."""
    w = weights.clone().requires_grad_(True)
    z = circuit(x, w)
    grad = torch.stack(
        [torch.autograd.grad(zi, w, retain_graph=True)[0].flatten() for zi in z],
        dim=1,
    )
    return z.detach(), grad.detach()


def validate_setup(X_train: torch.Tensor) -> Dict[str, Dict[str, float]]:
    """Check the manual noisy circuit against the template and the dtypes."""
    report: Dict[str, Dict[str, float]] = {}
    x = tile_features(X_train[:3], N_QUBITS)

    for init in INIT_CONFIGS:
        weights = sample_init_weights(init, N_QUBITS, SEED)
        # Move off the initial point so the identity block is not trivial.
        weights = weights + 0.3 * torch.randn(
            weights.shape, generator=torch.Generator().manual_seed(SEED)
        )
        z_ref, grad_ref = value_and_grads(
            build_reference_circuit(init, N_QUBITS), x, weights
        )
        z_man, grad_man = value_and_grads(
            build_noisy_circuit(init, N_QUBITS, 0.0), x, weights
        )
        errors = {
            "max_abs_expval_error": float((z_man - z_ref).abs().max()),
            "max_abs_gradient_error": float((grad_man - grad_ref).abs().max()),
        }
        if max(errors.values()) >= 1e-4:
            raise AssertionError(f"manual p=0 circuit disagrees with template: {init} {errors}")
        report[f"{init}_template_p0"] = errors

    # Exact identity at p = 0: <Z_0> = cos(x_0) on the first 64 train samples.
    x64 = tile_features(X_train[:IDENTITY_CHECK_SAMPLES], N_QUBITS)
    w_id = sample_init_weights("identity", N_QUBITS, SEED)
    with torch.no_grad():
        z_id = build_noisy_circuit("identity", N_QUBITS, 0.0)(x64, w_id)
    dev = (z_id - torch.cos(x64[:, 0])).abs()
    report["identity_p0_vs_cos"] = {
        "max_abs_error": float(dev.max()),
        "mean_abs_error": float(dev.mean()),
    }
    if float(dev.max()) >= 1e-4:
        raise AssertionError(f"identity block is not exact at p=0: {dev.max().item()}")

    # complex64 device vs complex128 reference at p = 0.02 (expval and gradient).
    x2 = tile_features(X_train[:2], N_QUBITS)
    for init in INIT_CONFIGS:
        w0 = sample_init_weights(init, N_QUBITS, SEED)
        results = {}
        for tag, cd, rd in (
            ("c64", C_DTYPE, R_DTYPE),
            ("c128", np.complex128, np.float64),
        ):
            circuit = build_noisy_circuit(init, N_QUBITS, 0.02, c_dtype=cd, r_dtype=rd)
            w = w0.clone().requires_grad_(True)
            z = circuit(x2, w)
            g = torch.autograd.grad(z.sum(), w)[0]
            results[tag] = (z.detach(), g.detach())
        diff = {
            "max_abs_expval_diff": float((results["c64"][0] - results["c128"][0]).abs().max()),
            "max_abs_gradient_diff": float((results["c64"][1] - results["c128"][1]).abs().max()),
        }
        if max(diff.values()) >= 1e-3:
            raise AssertionError(f"complex64 device disagrees with complex128: {init} {diff}")
        report[f"{init}_p002_c64_vs_c128"] = diff

    return report


# ---------------------------------------------------------------------------
# Gradient statistics at initialization
# ---------------------------------------------------------------------------
def initial_gradient_stats(
    circuit, weights: torch.Tensor, X: torch.Tensor, y: torch.Tensor
) -> Dict[str, float]:
    """Loss and gradient statistics at initialization on the full train set.

    ``grad_variance`` is Var(dLoss/dtheta) over the quantum parameters (a = 5,
    b = 0 fixed, readout parameters excluded). ``output_grad_variance`` is the
    same variance for d<Z_0>/dtheta without the readout, as in Experiment 2.
    """
    w = weights.clone().requires_grad_(True)
    z = circuit(X, w)
    mean_z = z.mean()
    loss = F.binary_cross_entropy_with_logits(
        INIT_OUTPUT_SCALE * z + INIT_OUTPUT_BIAS, y
    )
    grad_loss = torch.autograd.grad(loss, w, retain_graph=True)[0]
    grad_out = torch.autograd.grad(mean_z, w)[0]
    g = grad_loss.detach().double().flatten()
    go = grad_out.detach().double().flatten()
    return {
        "loss": float(loss.detach()),
        "mean_abs_grad": float(g.abs().mean()),
        "grad_variance": float(g.var(unbiased=False)),
        "output_mean_abs_grad": float(go.abs().mean()),
        "output_grad_variance": float(go.var(unbiased=False)),
    }


def identity_cos_deviation(
    circuit, weights: torch.Tensor, X: torch.Tensor
) -> Dict[str, float]:
    """Deviation of the initial <Z_0> from the exact identity value cos(x_0)."""
    with torch.no_grad():
        z = circuit(X, weights)
    dev = (z - torch.cos(X[:, 0])).abs()
    return {
        "max_abs_dev": float(dev.max()),
        "mean_abs_dev": float(dev.mean()),
    }


# ---------------------------------------------------------------------------
# Evaluation and training
# ---------------------------------------------------------------------------
def train_epoch(
    circuit,
    params: Sequence[torch.Tensor],
    optimizer: torch.optim.Optimizer,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    indices: torch.Tensor,
) -> float:
    """Train one pass over ``indices`` in mini-batches; return the mean loss."""
    weights, a, b = params
    running_loss = 0.0
    for start in range(0, len(indices), BATCH_SIZE):
        idx = indices[start : start + BATCH_SIZE]
        xb, yb = X_train[idx], y_train[idx]
        optimizer.zero_grad()
        z = circuit(xb, weights)
        loss = F.binary_cross_entropy_with_logits(a * z + b, yb)
        loss.backward()
        optimizer.step()
        running_loss += float(loss.detach()) * len(idx)
    return running_loss / len(indices)


def run_single(job: Tuple[str, float, int]) -> Dict:
    """Initialize, measure init gradients, train 20 epochs, evaluate one run."""
    init, noise_p, seed = job
    torch.set_num_threads(THREADS_PER_WORKER)
    run_start = time.perf_counter()

    X_train, y_train, X_test, y_test = load_moons()
    X_train = tile_features(X_train, N_QUBITS)
    X_test = tile_features(X_test, N_QUBITS)

    circuit = build_noisy_circuit(init, N_QUBITS, noise_p)
    weights = sample_init_weights(init, N_QUBITS, seed)
    a = torch.tensor(INIT_OUTPUT_SCALE)
    b = torch.tensor(INIT_OUTPUT_BIAS)

    init_grad = initial_gradient_stats(circuit, weights, X_train, y_train)
    cos_dev = (
        identity_cos_deviation(circuit, weights, X_train[:IDENTITY_CHECK_SAMPLES])
        if init == "identity"
        else None
    )

    with torch.no_grad():
        z_init = circuit(X_test, weights)
        init_logits = a * z_init + b
        init_test_loss = float(F.binary_cross_entropy_with_logits(init_logits, y_test))
        init_test_accuracy = float(((init_logits > 0).float() == y_test).float().mean())

    params = [weights, a, b]
    for p in params:
        p.requires_grad_(True)
    optimizer = torch.optim.Adam(params, lr=LEARNING_RATE)
    shuffle_gen = torch.Generator().manual_seed(seed)

    history: Dict[str, List[Optional[float]]] = {
        "epoch": [],
        "train_loss": [],
        "test_loss": [],
        "test_accuracy": [],
        "a": [],
        "b": [],
    }
    train_start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        perm = torch.randperm(len(y_train), generator=shuffle_gen)
        running_loss = train_epoch(circuit, params, optimizer, X_train, y_train, perm)

        test_loss: Optional[float] = None
        test_accuracy: Optional[float] = None
        if epoch in TEST_EVAL_EPOCHS:
            with torch.no_grad():
                z_test = circuit(X_test, weights)
                logits = a * z_test + b
                test_loss = float(F.binary_cross_entropy_with_logits(logits, y_test))
                test_accuracy = float(((logits > 0).float() == y_test).float().mean())

        history["epoch"].append(epoch)
        history["train_loss"].append(running_loss)
        history["test_loss"].append(test_loss)
        history["test_accuracy"].append(test_accuracy)
        history["a"].append(float(a.detach()))
        history["b"].append(float(b.detach()))
    train_time = time.perf_counter() - train_start

    return {
        "init": init,
        "noise_p": noise_p,
        "seed": seed,
        "init_grad": init_grad,
        "identity_cos_deviation": cos_dev,
        "init_test_loss": init_test_loss,
        "init_test_accuracy": init_test_accuracy,
        "final_test_loss": history["test_loss"][-1],
        "final_test_accuracy": history["test_accuracy"][-1],
        "final_a": history["a"][-1],
        "final_b": history["b"][-1],
        "history": history,
        "train_time_s": train_time,
        "run_time_s": time.perf_counter() - run_start,
    }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def aggregate_runs(runs: List[Dict]) -> List[Dict]:
    """Mean and population std over seeds for every (noise_p, init) pair."""
    aggregates = []
    for noise_p in NOISE_LEVELS:
        for init in INIT_CONFIGS:
            group = [
                r for r in runs if r["init"] == init and r["noise_p"] == noise_p
            ]
            entry = {
                "init": init,
                "noise_p": noise_p,
                "n_seeds": len(group),
            }

            def add(key: str, values: Sequence[float]) -> None:
                entry[f"{key}_mean"] = float(np.mean(values))
                entry[f"{key}_std"] = float(np.std(values))

            add("init_grad_variance", [r["init_grad"]["grad_variance"] for r in group])
            add("init_mean_abs_grad", [r["init_grad"]["mean_abs_grad"] for r in group])
            add(
                "init_output_grad_variance",
                [r["init_grad"]["output_grad_variance"] for r in group],
            )
            add("init_test_loss", [r["init_test_loss"] for r in group])
            add("init_test_accuracy", [r["init_test_accuracy"] for r in group])
            for key in ("final_test_loss", "final_test_accuracy", "final_a", "final_b"):
                add(key, [r[key] for r in group])
            aggregates.append(entry)
    return aggregates


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def plot_summary(runs: List[Dict], aggregates: List[Dict], output_path: Path) -> None:
    ink = "#222222"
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
    colors = {"standard": "#c0392b", "identity": "#1b9e77"}
    markers = {"standard": "o", "identity": "s"}
    offsets = {"standard": -0.06, "identity": 0.06}
    agg = {(e["init"], e["noise_p"]): e for e in aggregates}
    n_seeds = len(TRAIN_SEEDS)
    x = np.arange(len(NOISE_LEVELS))
    xlabels = [noise_label(p) for p in NOISE_LEVELS]

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.6), dpi=150, constrained_layout=True)
    (ax_loss, ax_acc), (ax_var, ax_curve) = axes

    def series(init: str, key: str):
        rows = [agg[(init, p)] for p in NOISE_LEVELS]
        return (
            np.array([r[f"{key}_mean"] for r in rows]),
            np.array([r[f"{key}_std"] for r in rows]),
        )

    def label_noise_axis(ax) -> None:
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels)
        ax.set_xlim(-0.4, len(NOISE_LEVELS) - 0.6 + 0.2)
        ax.set_xlabel("Single-gate depolarizing probability p")
        ax.grid(False, axis="x")

    def plot_metric(
        ax, key: str, scale: float = 1.0, annotate: bool = False,
        show_seed_points: bool = True,
    ) -> None:
        for init in INIT_CONFIGS:
            mean, std = series(init, key)
            mean, std = scale * mean, scale * std
            xpos = x + offsets[init]
            ax.errorbar(
                xpos, mean, yerr=std, fmt=markers[init] + "-", color=colors[init],
                lw=2, ms=8, mec="white", mew=1.2, capsize=4,
                label=INIT_TITLES[init], zorder=3,
            )
            if show_seed_points:
                for i, noise_p in enumerate(NOISE_LEVELS):
                    pts = [
                        scale * r[key]
                        for r in runs
                        if r["init"] == init and r["noise_p"] == noise_p
                    ]
                    ax.scatter(
                        np.full(len(pts), xpos[i]), pts, s=14, color=colors[init],
                        alpha=0.45, lw=0, zorder=2,
                    )
            if annotate:
                for xi, m, s in zip(xpos, mean, std):
                    ax.annotate(
                        f"{m:.2g}", (xi, m + s), xytext=(0, 5),
                        textcoords="offset points", ha="center", color=ink,
                        fontsize=9.5,
                    )

    # (a) Final test loss ---------------------------------------------------
    plot_metric(ax_loss, "final_test_loss")
    label_noise_axis(ax_loss)
    ax_loss.set_ylim(bottom=0)
    ax_loss.set_ylabel("Final test loss (exact readout)")
    ax_loss.set_title(f"(a) Final test loss after {EPOCHS} epochs")
    ax_loss.legend(loc="upper left")

    # (b) Final test accuracy ----------------------------------------------
    plot_metric(ax_acc, "final_test_accuracy", scale=100.0)
    label_noise_axis(ax_acc)
    ax_acc.set_ylabel("Final test accuracy (%)")
    ax_acc.set_title(f"(b) Final test accuracy after {EPOCHS} epochs")
    ax_acc.set_ylim(85, 100)
    ax_acc.legend(loc="lower left")

    # (c) Init Var(g) -------------------------------------------------------
    plot_metric(ax_var, "init_grad_variance", annotate=True, show_seed_points=False)
    label_noise_axis(ax_var)
    ax_var.set_yscale("log")
    ax_var.set_ylabel("Init Var(g) (log scale)")
    ax_var.set_title("(c) Initial loss-gradient variance vs. gate noise")
    ax_var.legend(loc="lower left")

    # (d) Test-loss curves at the highest noise, noiseless reference --------
    epochs = np.array(TEST_EVAL_EPOCHS)
    for init in INIT_CONFIGS:
        for noise_p, style, lw, alpha in ((NOISE_LEVELS[-1], "-", 2.0, 1.0), (0.0, "--", 1.5, 0.8)):
            curves = np.array(
                [
                    [
                        r["history"]["test_loss"][e - 1]
                        for e in TEST_EVAL_EPOCHS
                    ]
                    for r in runs
                    if r["init"] == init and r["noise_p"] == noise_p
                ],
                dtype=float,
            )
            mean, std = curves.mean(axis=0), curves.std(axis=0)
            label = f"{INIT_TITLES[init]}, p = {noise_label(noise_p)}"
            ax_curve.plot(
                epochs, mean, style, color=colors[init], lw=lw, alpha=alpha,
                marker=markers[init], ms=6, mec="white", mew=1.0,
                label=label, zorder=3 if noise_p > 0 else 2,
            )
            if noise_p > 0:
                ax_curve.fill_between(
                    epochs, mean - std, mean + std, color=colors[init],
                    alpha=0.14, lw=0,
                )
    ax_curve.set_xticks(epochs)
    ax_curve.set_xlim(epochs[0] - 0.5, epochs[-1] + 0.5)
    ax_curve.set_ylim(bottom=0)
    ax_curve.set_xlabel("Training epoch")
    ax_curve.set_ylabel("Test loss (exact readout)")
    ax_curve.set_title(f"(d) Test loss at p = {noise_label(NOISE_LEVELS[-1])} vs. noiseless")
    ax_curve.legend(loc="upper right", fontsize=9.5)

    fig.suptitle(
        f"Experiment 04 - Depolarizing gate noise vs. initialization ({N_QUBITS} qubits, "
        f"depth {DEPTH}, make_moons; mean ± std over {n_seeds} seeds)",
        fontsize=13,
    )
    fig.savefig(output_path, dpi=150, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Logging / reporting
# ---------------------------------------------------------------------------
def fmt_opt(value: Optional[float], spec: str = ".6f") -> str:
    return "" if value is None else format(value, spec)


def write_epoch_log(runs: List[Dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "init", "n_qubits", "noise_p", "seed", "epoch", "train_loss",
                "test_loss", "test_accuracy", "a", "b",
            ]
        )
        for run in runs:
            h = run["history"]
            for i, epoch in enumerate(h["epoch"]):
                writer.writerow(
                    [
                        run["init"],
                        N_QUBITS,
                        noise_label(run["noise_p"]),
                        run["seed"],
                        epoch,
                        f"{h['train_loss'][i]:.6f}",
                        fmt_opt(h["test_loss"][i]),
                        fmt_opt(h["test_accuracy"][i]),
                        f"{h['a'][i]:.6f}",
                        f"{h['b'][i]:.6f}",
                    ]
                )


def write_init_gradients_log(runs: List[Dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "init", "n_qubits", "noise_p", "seed", "loss", "mean_abs_grad",
                "grad_variance", "output_mean_abs_grad", "output_grad_variance",
                "init_cos_max_abs_dev", "a_init", "b_init",
            ]
        )
        for run in runs:
            g = run["init_grad"]
            dev = run["identity_cos_deviation"]
            writer.writerow(
                [
                    run["init"],
                    N_QUBITS,
                    noise_label(run["noise_p"]),
                    run["seed"],
                    f"{g['loss']:.6f}",
                    f"{g['mean_abs_grad']:.6e}",
                    f"{g['grad_variance']:.6e}",
                    f"{g['output_mean_abs_grad']:.6e}",
                    f"{g['output_grad_variance']:.6e}",
                    "" if dev is None else f"{dev['max_abs_dev']:.6e}",
                    f"{INIT_OUTPUT_SCALE:g}",
                    f"{INIT_OUTPUT_BIAS:g}",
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
    print(
        f"\nExperiment 04 summary | {N_QUBITS} qubits | depth {DEPTH} | "
        f"{EPOCHS} epochs | batch {BATCH_SIZE} | Adam lr {LEARNING_RATE} | "
        f"mean ± std over {len(TRAIN_SEEDS)} seeds\n"
    )
    print_table(
        [
            "Init", "Noise p", "Init Var(g)", "Init |g|", "Final test loss",
            "Final test acc", "Final a",
        ],
        [
            [
                INIT_TITLES[e["init"]],
                noise_label(e["noise_p"]),
                f"{e['init_grad_variance_mean']:.2e} ± {e['init_grad_variance_std']:.1e}",
                f"{e['init_mean_abs_grad_mean']:.2e}",
                f"{e['final_test_loss_mean']:.3f} ± {e['final_test_loss_std']:.3f}",
                f"{e['final_test_accuracy_mean']:.1%} ± {e['final_test_accuracy_std']:.1%}",
                f"{e['final_a_mean']:.2f}",
            ]
            for e in aggregates
        ],
    )
    print("\nPer-seed results:")
    print_table(
        [
            "Init", "Noise p", "Seed", "Init Var(g)", "Test loss", "Test acc",
            "Final a", "Time (s)",
        ],
        [
            [
                INIT_TITLES[r["init"]],
                noise_label(r["noise_p"]),
                str(r["seed"]),
                f"{r['init_grad']['grad_variance']:.2e}",
                f"{r['final_test_loss']:.3f}",
                f"{r['final_test_accuracy']:.1%}",
                f"{r['final_a']:.2f}",
                f"{r['run_time_s']:.0f}",
            ]
            for r in runs
        ],
    )
    print(
        "\nInit Var(g) = variance of dLoss/dtheta over the 108 quantum parameters "
        "at initialization on the full training set (a = 5, b = 0; readout "
        "parameters excluded).\nNoise model: single-qubit depolarizing after every "
        "single-qubit gate, two-qubit depolarizing after every CNOT, with error "
        "probability p.\nTest metrics use exact density-matrix expectation values "
        f"and are evaluated at epochs {', '.join(map(str, TEST_EVAL_EPOCHS))}."
    )


# ---------------------------------------------------------------------------
# Timing check
# ---------------------------------------------------------------------------
def run_timing_check() -> None:
    """Time one training epoch and one test pass for each noise regime."""
    torch.set_num_threads(THREADS_PER_WORKER)
    X_train, y_train, X_test, y_test = load_moons()
    validation = validate_setup(X_train)
    worst = max(v for errors in validation.values() for v in errors.values())
    X_train = tile_features(X_train, N_QUBITS)
    X_test = tile_features(X_test, N_QUBITS)
    n_batches = (len(y_train) + BATCH_SIZE - 1) // BATCH_SIZE
    print(
        f"Setup validated (worst max abs error {worst:.1e})\n"
        f"Timing check: {N_QUBITS} qubits, default.mixed, dtype complex64, "
        f"1 epoch = {n_batches} batches of {BATCH_SIZE}, test pass = {len(y_test)} samples\n"
    )
    for noise_p in (0.0, 0.02):
        for init in INIT_CONFIGS:
            circuit = build_noisy_circuit(init, N_QUBITS, noise_p)
            weights = sample_init_weights(init, N_QUBITS, TRAIN_SEEDS[0])
            a = torch.tensor(INIT_OUTPUT_SCALE)
            b = torch.tensor(INIT_OUTPUT_BIAS)
            t0 = time.perf_counter()
            g = initial_gradient_stats(circuit, weights, X_train, y_train)
            t_init = time.perf_counter() - t0

            params = [
                weights.clone().requires_grad_(True),
                a.clone().requires_grad_(True),
                b.clone().requires_grad_(True),
            ]
            optimizer = torch.optim.Adam(params, lr=LEARNING_RATE)
            t0 = time.perf_counter()
            train_epoch(
                circuit, params, optimizer, X_train, y_train, torch.arange(len(y_train))
            )
            t_epoch = time.perf_counter() - t0
            with torch.no_grad():
                t0 = time.perf_counter()
                z_test = circuit(X_test, params[0])
                t_test = time.perf_counter() - t0
            print(
                f"p={noise_label(noise_p):<5} {init:8s} | init stats {t_init:5.1f}s | "
                f"1 epoch {t_epoch:5.1f}s | test pass {t_test:4.1f}s | "
                f"estimated 20-epoch run "
                f"{t_init + t_test + EPOCHS * (t_epoch + t_test * len(TEST_EVAL_EPOCHS) / EPOCHS):5.0f}s"
            )
    print("\nTiming check only; no results were written.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    if "--timing-check" in sys.argv:
        run_timing_check()
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    X_train, y_train, X_test, y_test = load_moons()
    print(
        f"Loaded make_moons: {len(y_train)} train / {len(y_test)} test samples; "
        f"{N_QUBITS} qubits, depth {DEPTH}, density-matrix simulator default.mixed"
    )
    validation = validate_setup(X_train)
    worst = max(v for errors in validation.values() for v in errors.values())
    print(f"Setup validated (worst max abs error {worst:.1e})")

    # Longest jobs (p > 0) first so the pool finishes without a long tail.
    jobs = [
        (init, noise_p, seed)
        for noise_p in sorted(NOISE_LEVELS, reverse=True)
        for seed in TRAIN_SEEDS
        for init in INIT_CONFIGS
    ]
    print(
        f"Running {len(jobs)} jobs with {N_WORKERS} worker processes "
        f"({THREADS_PER_WORKER} thread each) ...",
        flush=True,
    )
    runs: List[Dict] = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = [pool.submit(run_single, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), start=1):
            run = future.result()
            runs.append(run)
            print(
                f"[{done:2d}/{len(jobs)}] {run['init']:8s} p={noise_label(run['noise_p']):<5s} "
                f"seed {run['seed']} | init Var(g)={run['init_grad']['grad_variance']:.2e} | "
                f"test loss={run['final_test_loss']:.3f} | "
                f"acc={run['final_test_accuracy']:.1%} | {run['run_time_s']:.0f}s",
                flush=True,
            )
    wall_time = time.perf_counter() - start

    runs.sort(
        key=lambda r: (
            NOISE_LEVELS.index(r["noise_p"]),
            INIT_CONFIGS.index(r["init"]),
            r["seed"],
        )
    )
    aggregates = aggregate_runs(runs)

    figure_path = RESULTS_DIR / "exp04_hardware_noise.png"
    metrics_path = RESULTS_DIR / "exp04_metrics.json"
    epoch_log_path = RESULTS_DIR / "exp04_epoch_log.csv"
    grad_log_path = RESULTS_DIR / "exp04_init_gradients.csv"

    summary = {
        "experiment": "exp04_hardware_noise",
        "config": {
            "seed": SEED,
            "train_seeds": list(TRAIN_SEEDS),
            "n_qubits": N_QUBITS,
            "depth": DEPTH,
            "block_layers": BLOCK_LAYERS,
            "n_quantum_params": 3 * N_QUBITS * DEPTH,
            "init_configs": list(INIT_CONFIGS),
            "noise_levels": list(NOISE_LEVELS),
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "optimizer": "adam",
            "learning_rate": LEARNING_RATE,
            "n_samples": N_SAMPLES,
            "noise": NOISE,
            "test_fraction": TEST_FRACTION,
            "init_output_scale": INIT_OUTPUT_SCALE,
            "init_output_bias": INIT_OUTPUT_BIAS,
            "test_eval_epochs": list(TEST_EVAL_EPOCHS),
            "simulator": "default.mixed (density matrix)",
            "c_dtype": "complex64",
            "r_dtype": "float32",
            "interface": "torch",
            "diff_method": "backprop",
            "noise_model": (
                "single-qubit depolarizing after every single-qubit gate (RY encoding "
                "and Rot in every layer; X, Y, Z each with probability p/3) and "
                "two-qubit depolarizing after every CNOT (15 non-identity two-qubit "
                "Paulis each with probability p/15); same channels in forward and "
                "inverse blocks of the identity circuit"
            ),
            "grad_variance_definition": (
                "variance of dLoss/dtheta over the quantum circuit parameters at "
                "initialization on the full training set (a and b excluded)"
            ),
            "n_workers": N_WORKERS,
            "threads_per_worker": THREADS_PER_WORKER,
            "wall_time_s": wall_time,
        },
        "setup_validation": validation,
        "aggregate": aggregates,
        "runs": runs,
    }
    # Save raw results before plotting so a plot error cannot lose a run.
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
