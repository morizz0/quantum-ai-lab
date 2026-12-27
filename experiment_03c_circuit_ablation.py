#!/usr/bin/env python3
"""Experiment 03c - Why does the mirrored circuit train better with few shots?

Experiment 3b (10 qubits, no gate noise, 16 shots) found that most of the identity-block
advantage comes from the mirrored circuit itself: with random starts it ends 17 points above
the standard circuit although both begin with nearly the same gradient SNR. This script
changes one feature at a time. All arms have 6 rotation layers (180 parameters) and random
starts; "ring h" is a ring of 10 CNOTs with range h, "ring h^-1" its inverse.

  six         R 1 R 2 R 3 R 4 R 5 R 6              standard circuit      60 CNOTs
  five        R 1 R 2 R 3 R 4 R 5 R                no final ring         50 CNOTs
  four        R 1 R 2 R R 3 R 4 R                  one ring fewer        40 CNOTs
  palindrome  R 1 R 2 R R 2 R 1 R                  same ranges as below  40 CNOTs
  mirrored    R 1 R 2 R R 2^-1 R 1^-1 R            Experiment 3b circuit 40 CNOTs
  mirrored6   R 1 R 2 R 3 R 3^-1 R 2^-1 R 1^-1     mirrored, 6 rings     60 CNOTs

Predictions written before the training runs
--------------------------------------------
  Count:   if fewer CNOTs help, accuracy rises from six to five to four, and mirrored6
           stays near six.
  Mirror:  if mirroring helps (training can make halves cancel), palindrome stays near
           six, while mirrored and mirrored6 do well.
A pilot without training showed that at random angles the typical output of every arm is at
the fully scrambled level, |<Z_0>| ~ 2^(-n/2).

Main metric: accuracy at epoch 15 of 16-shot training with 16-shot readout, 20 seeds, paired
differences with uncorrected 95% t intervals. Exact training with 16-shot readout (10 seeds)
shows whether an effect is specific to few-shot training. Logged during training: gradient
SNR and the spread of <Z_0> over the test set. Settings, simulator, initial weights and, for
six and mirrored, the shot noise match Experiment 3b.

Added after seeing the results (exploratory): neither prediction explains why ``mirrored``
beats ``palindrome`` (same CNOT count) while ``mirrored6`` gains nothing, so ``locality``
measures how scrambled the circuit is. It writes the observable Z_0, evolved back through the
circuit, as a sum of Pauli strings and reports the squared weight on strings that involve at
most 3 of the 10 qubits, before and after training (fully scrambled: 0.35%).

Head-start test (prediction written before it ran, on new seeds): in the first runs all
failures of the mirrored circuit had a fully scrambled start. ``headstart_test`` draws new
random starts of the mirrored circuit and compares 20 scrambled ones (local share < 0.5%)
with 20 that keep a small local part (> 1%). Prediction: the scrambled ones end lower. The
palindrome circuit with the same scrambled angles shows what remains without a head start.

Usage: python experiment_03c_circuit_ablation.py [--validate-only | --analyze-only]
--analyze-only recomputes statistics, locality and the figure from the saved runs.
Outputs in results/: exp03c_summary.png, exp03c_metrics.json, exp03c_epoch_log.csv,
exp03c_init_gradients.csv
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
TRAIN_SHOTS = (16, 0)  # 0 = exact
SEEDS = {16: tuple(range(42, 62)), 0: tuple(range(42, 52))}
EPOCHS = 15
BATCH_SIZE = 32
LEARNING_RATE = 0.05
INIT_OUTPUT_SCALE = 5.0
RANDOM_DRAWS = 300  # random weight draws for the output size without training
VALIDATION_LIMIT = 1e-5
HEADSTART_SEED0, HEADSTART_RUNS = 1000, 20  # new seeds, runs per group
SCRAMBLED_BELOW, LOCAL_ABOVE = 0.005, 0.01  # initial local share
LOCAL_WEIGHT = 3  # Pauli strings on at most this many qubits count as local

ARMS = ("six", "five", "four", "palindrome", "mirrored", "mirrored6")
ARM_TITLES = {
    "six": "6 rings (standard)",
    "five": "5 rings",
    "four": "4 rings, ranges 1-2-3-4",
    "palindrome": "4 rings, ranges 1-2-2-1",
    "mirrored": "4 rings, mirrored",
    "mirrored6": "6 rings, mirrored",
}
# Random-stream index of each arm; six and mirrored reuse their Experiment 3b streams.
SHOT_STREAM = {"six": 0, "mirrored": 3, "five": 4, "four": 5, "palindrome": 6, "mirrored6": 7}
SHORT_TITLES = {
    "six": "6 rings\n(standard)", "five": "5 rings", "four": "4 rings\n1-2-3-4",
    "palindrome": "4 rings\n1-2-2-1", "mirrored": "4 rings\nmirrored", "mirrored6": "6 rings\nmirrored",
}
COMPARISONS = (  # the first four steps add up to the fifth
    ("five", "six", "Drop the final ring"),
    ("four", "five", "Drop one more ring"),
    ("palindrome", "four", "Use ranges 1-2-2-1"),
    ("mirrored", "palindrome", "Invert the second half"),
    ("mirrored", "six", "All four steps"),
    ("mirrored6", "six", "Mirror at 60 CNOTs"),
    ("mirrored", "mirrored6", "Mirrored: 40 vs. 60 CNOTs"),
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
    """Gate schedule as (kind, index, inverse); ring index l has CNOT range l + 1."""
    if arm in ("six", "five"):
        ops = [op for l in range(6) for op in (("rot", l, False), ("ring", l, False))]
        return ops if arm == "six" else ops[:-1]
    ops = [("rot", 0, False), ("ring", 0, False), ("rot", 1, False), ("ring", 1, False), ("rot", 2, False)]
    if arm == "mirrored6":
        ops += [("ring", 2, False), ("rot", 5, True), ("ring", 2, True), ("rot", 4, True)]
        return ops + [("ring", 1, True), ("rot", 3, True), ("ring", 0, True)]
    third, fourth = {
        "four": ((2, False), (3, False)),
        "palindrome": ((1, False), (0, False)),
        "mirrored": ((1, True), (0, True)),
    }[arm]
    return ops + [("rot", 5, True), ("ring", *third), ("rot", 4, True), ("ring", *fourth), ("rot", 3, True)]


def init_weights(seed: int) -> torch.Tensor:
    """The random base draw of Experiments 3 and 3b, shared by all arms."""
    gen = torch.Generator().manual_seed(seed + 1000 * N_QUBITS)
    return torch.empty(6, N_QUBITS, 3).uniform_(-np.pi, np.pi, generator=gen)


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
    """<Z_0>, gradients and shifted values vs. a gate-by-gate PennyLane circuit."""
    report, rng = {}, np.random.default_rng(0)
    for arm in ARMS:

        @qml.qnode(qml.device("default.qubit", wires=N_QUBITS), interface="torch", diff_method="backprop")
        def circuit(x, w):
            qml.AngleEmbedding(x, wires=range(N_QUBITS), rotation="Y")
            for kind, idx, inverse in schedule(arm):
                if kind == "rot":
                    for i in range(N_QUBITS):
                        gate = qml.adjoint(qml.Rot) if inverse else qml.Rot
                        gate(w[idx, i, 0], w[idx, i, 1], w[idx, i, 2], wires=i)
                else:
                    cnots = [(c, (c + idx + 1) % N_QUBITS) for c in range(N_QUBITS)]
                    for wires in cnots[::-1] if inverse else cnots:
                        qml.CNOT(wires=wires)
            return qml.expval(qml.PauliZ(0))

        w = init_weights(42)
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
    w = torch.empty(6, N_QUBITS, 3).uniform_(
        -np.pi, np.pi, generator=torch.Generator().manual_seed(42)
    )
    _, s = sim.expvals_and_shifts(X[:8], w)
    return (s[:, 0] - s[:, 1]).abs().amax(1) > 1e-5


def random_output_size(arm: str) -> Dict[str, float]:
    """RMS of <Z_0> over the training data for random weights, without training."""
    X, *_ = load_moons()
    sim, gen = TwoSidedSimulator(arm), torch.Generator().manual_seed(0)
    draws = [torch.empty(6, N_QUBITS, 3).uniform_(-np.pi, np.pi, generator=gen) for _ in range(RANDOM_DRAWS)]
    rms = np.array([float(sim.expvals(X[:72], w).pow(2).mean().sqrt()) for w in draws])
    q = np.percentile(rms, [50, 95])
    return {"mean": float(rms.mean()), "median": float(q[0]), "p95": float(q[1]), "max": float(rms.max())}


def run_single(job: Tuple[str, int, int]) -> Dict:
    arm, shots, seed = job
    torch.set_num_threads(1)
    start = time.perf_counter()
    X_train, y_train, X_test, y_test = load_moons()
    sim, w = TwoSidedSimulator(arm), init_weights(seed)
    a, b = torch.tensor(INIT_OUTPUT_SCALE), torch.tensor(0.0)
    train_seed = np.random.SeedSequence([seed, shots, SHOT_STREAM[arm]]).generate_state(3)[0]
    shot_gen = torch.Generator().manual_seed(int(train_seed))
    shuffle_gen = torch.Generator().manual_seed(seed)
    live = live_mask(sim, X_train)
    # Exact training only: mask rounding noise on dead parameters (see Experiment 3b).
    mask = live if shots == 0 else torch.ones_like(live)

    optimizer = torch.optim.Adam([w, a, b], lr=LEARNING_RATE)
    history = {k: [] for k in ("test_loss", "acc_exact", "acc_16", "z_spread", "signal_rms", "snr")}
    first_step = None
    for _ in range(EPOCHS):
        signal, noise = [], []
        perm = torch.randperm(len(y_train), generator=shuffle_gen)
        for i in range(0, len(perm), BATCH_SIZE):
            idx = perm[i : i + BATCH_SIZE]
            v = sim.expvals_and_shifts(X_train[idx], w)
            exact = loss_gradient(*v, y_train[idx], a, b, 0, None)[0]
            g, a.grad, b.grad = loss_gradient(*v, y_train[idx], a, b, shots, shot_gen)
            signal.append(float((exact[live] ** 2).mean()))
            noise.append(float(((g - exact)[live] ** 2).mean()))
            if first_step is None:
                first_step = {
                    "n_live_params": int(live.sum()), "signal_rms": math.sqrt(signal[0]),
                    "snr": math.sqrt(signal[0] / noise[0]) if shots else None,
                }
            w.grad = (g * mask).reshape(w.shape)
            optimizer.step()
        z = sim.expvals(X_test, w)
        logits = a * z + b
        history["test_loss"].append(float(F.binary_cross_entropy_with_logits(logits, y_test)))
        history["acc_exact"].append(float(((logits > 0) == (y_test > 0.5)).double().mean()))
        history["acc_16"].append(finite_shot_accuracy(z, y_test, float(a), float(b), 16))
        history["z_spread"].append(float(z.std(unbiased=False)))
        history["signal_rms"].append(math.sqrt(np.mean(signal)))
        history["snr"].append(math.sqrt(np.mean(signal) / np.mean(noise)) if shots else 0.0)
    return {
        "arm": arm, "train_shots": shots, "seed": seed, "init": first_step,
        "history": {k: [round(v, 6) for v in h] for k, h in history.items()},
        "final_a": float(a), "final_b": float(b),
        "final_weights": [round(v, 4) for v in w.flatten().tolist()],
        "test_z": [round(v, 5) for v in z.tolist()],
        "run_time_s": time.perf_counter() - start,
    }


# ----------------------------------------------------------------- locality
@torch.no_grad()
def pauli_weights(arm: str, w: torch.Tensor) -> np.ndarray:
    """Squared Pauli coefficients of U^dagger Z_0 U, summed by number of qubits involved."""
    n, sim = N_QUBITS, TwoSidedSimulator(arm)
    rest = torch.eye(2**n, dtype=torch.complex64)[: 2 ** (n - 1)]
    for kind, idx, inverse in reversed(sim.ops):
        if kind == "ring":
            rest = rest[:, sim.rings[(idx, not inverse)]]
        else:
            rest = sim._rotate_all(rest, sim._gates(w[idx], inverse).mT)
    observable = 2 * (rest.conj().T @ rest) - torch.eye(2**n)
    c = observable.reshape((2,) * (2 * n)).permute([k for q in range(n) for k in (q, q + n)])
    to_pauli = torch.tensor(
        [[1, 0, 0, 1], [0, 1, 1, 0], [0, 1j, -1j, 0], [1, 0, 0, -1]], dtype=torch.complex64
    ) / 2
    for _ in range(n):  # contract the leading axis and append it
        c = (to_pauli @ c.reshape(4, -1)).T
    digits = np.array(np.unravel_index(np.arange(4**n), (4,) * n))
    return np.bincount((digits > 0).sum(0), weights=(c.reshape(-1).abs() ** 2).numpy(), minlength=n + 1)


def locality(job: Tuple[str, int, List[float]]) -> Dict[str, Dict[str, float]]:
    arm, seed, final_weights = job
    torch.set_num_threads(1)
    out = {}
    for tag, w in (("init", init_weights(seed)), ("final", torch.tensor(final_weights).reshape(6, N_QUBITS, 3))):
        p = pauli_weights(arm, w)
        if abs(p.sum() - 1) > 1e-4:
            raise AssertionError(f"Pauli weights do not sum to 1: {arm} {p.sum()}")
        out[tag] = {"local_share": float(p[: LOCAL_WEIGHT + 1].sum()), "mean_qubits": float(p @ np.arange(N_QUBITS + 1))}
    return out


def initial_local_share(seed: int) -> float:
    torch.set_num_threads(1)
    return float(pauli_weights("mirrored", init_weights(seed))[: LOCAL_WEIGHT + 1].sum())


def welch(a: np.ndarray, b: np.ndarray) -> Dict:
    """Difference of two independent means with a 95% Welch interval."""
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    d, half = a.mean() - b.mean(), stats.t.ppf(0.975, dof) * math.sqrt(va + vb)
    return {"mean": float(d), "ci95": [float(d - half), float(d + half)]}


def headstart_test(pool) -> Dict:
    """Mirrored circuit from scrambled vs. slightly local random starts (new seeds)."""
    candidates = range(HEADSTART_SEED0, HEADSTART_SEED0 + 150)
    share = dict(zip(candidates, pool.map(initial_local_share, candidates)))
    scrambled = [s for s in candidates if share[s] < SCRAMBLED_BELOW][:HEADSTART_RUNS]
    local = [s for s in candidates if share[s] > LOCAL_ABOVE][:HEADSTART_RUNS]
    assert len(scrambled) == len(local) == HEADSTART_RUNS
    jobs = {
        "mirrored, scrambled start": [("mirrored", 16, s) for s in scrambled],
        "mirrored, slightly local start": [("mirrored", 16, s) for s in local],
        "palindrome, same scrambled angles": [("palindrome", 16, s) for s in scrambled],
    }
    runs = list(pool.map(run_single, sum(jobs.values(), [])))
    groups, acc = {}, {}
    for i, name in enumerate(jobs):
        rows = runs[i * HEADSTART_RUNS : (i + 1) * HEADSTART_RUNS]
        acc[name] = np.array([r["history"]["acc_16"][-1] for r in rows])
        groups[name] = {
            "seeds": [r["seed"] for r in rows], "acc_16": acc[name].tolist(),
            "test_loss": [r["history"]["test_loss"][-1] for r in rows],
            "acc_16_by_epoch": np.mean([r["history"]["acc_16"] for r in rows], 0).tolist(),
            "mean": float(acc[name].mean()), "std": float(acc[name].std()), "n_below_75": int((acc[name] < 0.75).sum()),
        }
    a, b, c = acc.values()
    return {
        "initial_local_share": {str(s): v for s, v in share.items()}, "groups": groups,
        "local_minus_scrambled": welch(b, a), "mirrored_minus_palindrome_scrambled": paired(a - c),
        "share_of_starts": {"scrambled": float(np.mean([v < SCRAMBLED_BELOW for v in share.values()])),
                            "local": float(np.mean([v > LOCAL_ABOVE for v in share.values()]))},
    }


# --------------------------------------------------------------- statistics
def index_runs(runs) -> Dict:
    return {(r["arm"], r["train_shots"], r["seed"]): r for r in runs}


def values(table, arm, shots, key, epoch=EPOCHS) -> np.ndarray:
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
            entry["n_below_75"] = int((values(table, arm, shots, "acc_16") < 0.75).sum())
            for key in ("test_loss", "acc_exact", "acc_16", "z_spread", "snr"):
                v = values(table, arm, shots, key)
                entry[f"{key}_mean"], entry[f"{key}_std"] = float(v.mean()), float(v.std())
            for tag in ("init", "final"):
                share = np.array([r["locality"][tag]["local_share"] for r in rows])
                entry[f"local_share_{tag}_mean"] = float(share.mean())
                entry[f"local_share_{tag}_median"] = float(np.median(share))
                entry[f"mean_qubits_{tag}"] = float(np.mean([r["locality"][tag]["mean_qubits"] for r in rows]))
            entry["snr_epoch1_mean"] = float(values(table, arm, shots, "snr", 1).mean())
            out.append(entry)
    return out


def compare(runs) -> List[Dict]:
    table = index_runs(runs)
    return [
        {
            "first": first, "second": second, "label": label, "train_shots": shots,
            **{k: paired(values(table, first, shots, k) - values(table, second, shots, k)) for k in ("acc_16", "test_loss")},
        }
        for first, second, label in COMPARISONS
        for shots in TRAIN_SHOTS
    ]


# ------------------------------------------------------------------- figure
COLORS = dict(zip(("mirrored6", "mirrored", "six", "five", "four", "palindrome"), ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']))
MARKERS = {"six": "o", "five": "P", "four": "D", "palindrome": "v", "mirrored": "^", "mirrored6": "s"}


def plot_summary(runs, comparisons, path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
            "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y",
            "grid.color": "#e6e6e6", "legend.frameon": False, "text.color": "#222222",
        }
    )
    table, epochs = index_runs(runs), np.arange(1, EPOCHS + 1)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.8), constrained_layout=True)
    ax = axes[0, 0]
    for arm in ARMS:
        h = 100 * np.array([table[(arm, 16, s)]["history"]["acc_16"] for s in SEEDS[16]])
        ax.plot(epochs, h.mean(0), color=COLORS[arm], lw=2, marker=MARKERS[arm], markevery=2, ms=7, mec="white", label=ARM_TITLES[arm])
    ax.set_ylim(top=89)
    ax.set_title("(a) 16-shot training, 16-shot readout (means)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(loc="upper left", fontsize=9.5, ncol=2)
    ax = axes[0, 1]
    for j, arm in enumerate(ARMS):
        rows = [table[(arm, 16, s)]["locality"] for s in SEEDS[16]]
        v, start = (100 * np.array([r[tag]["local_share"] for r in rows]) for tag in ("final", "init"))
        ax.scatter(j + np.linspace(-0.18, 0.18, len(v)), np.sort(v), color=COLORS[arm], s=22, alpha=0.6, lw=0)
        ax.plot([j - 0.28, j + 0.28], [v.mean()] * 2, color=COLORS[arm], lw=3)
        ax.plot([j - 0.28, j + 0.28], [start.mean()] * 2, color="#222222", lw=1.5, ls=":", label="mean before training" if j == 0 else None)
    ax.set_xticks(range(len(ARMS)))
    ax.set_xticklabels([SHORT_TITLES[arm] for arm in ARMS], fontsize=9.5)
    ax.set_title(f"(b) Signal on at most {LOCAL_WEIGHT} of {N_QUBITS} qubits after 16-shot training")
    ax.set_ylabel("Share of the observable (%)")
    ax.legend(loc="upper left", fontsize=9.5)
    ax = axes[1, 0]
    for j, arm in enumerate(ARMS):
        v = 100 * values(table, arm, 16, "acc_16")
        ax.scatter(j + np.linspace(-0.18, 0.18, len(v)), np.sort(v), color=COLORS[arm], s=22, alpha=0.6, lw=0)
        ax.plot([j - 0.28, j + 0.28], [v.mean()] * 2, color=COLORS[arm], lw=3)
    ax.set_xticks(range(len(ARMS)))
    ax.set_xticklabels([SHORT_TITLES[arm] for arm in ARMS], fontsize=9.5)
    ax.set_title(f"(c) Accuracy at epoch {EPOCHS}, one dot per seed (bar: mean)")
    ax.set_ylabel("Test accuracy (%)")
    ax = axes[1, 1]
    ax.axvline(0, color="#666666", lw=1)
    ax.grid(axis="x", color="#e6e6e6")
    ax.grid(False, axis="y")
    shown = COMPARISONS[:6]
    for shots, color, marker, dy, label in (
        (16, "#222222", "o", -0.13, "16-shot training"), (0, "#8a8a8a", "D", 0.13, "exact training, 16-shot readout"),
    ):
        rows = [e["acc_16"] for name in shown for e in comparisons if (e["label"], e["train_shots"]) == (name[2], shots)]
        mean = 100 * np.array([r["mean"] for r in rows])
        ci = 100 * np.array([r["ci95"] for r in rows]).T
        ax.errorbar(mean, np.arange(len(shown)) + dy, xerr=[mean - ci[0], ci[1] - mean], color=color, marker=marker,
                    ls="none", ms=7, mec="white", capsize=4, elinewidth=1.8, label=label)
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels([s[2] for s in shown])
    ax.set_ylim(len(shown) + 0.2, -0.5)
    ax.set_title("(d) Effect of each circuit change (paired, 95% CI)")
    ax.set_xlabel("Accuracy difference (points)")
    ax.legend(loc="lower right", fontsize=9.5)
    fig.suptitle(
        f"Experiment 03c - Which circuit feature helps few-shot training? ({N_QUBITS} qubits, no gate noise, random starts, "
        f"{len(SEEDS[16])} seeds)", fontsize=12.5,
    )
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------- main
def write_logs(runs) -> None:
    keys = list(runs[0]["history"])
    with open(RESULTS_DIR / "exp03c_epoch_log.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["arm", "train_shots", "seed", "epoch"] + keys)
        for r in runs:
            for e in range(EPOCHS):
                out.writerow([r["arm"], r["train_shots"] or "exact", r["seed"], e + 1]
                             + [f"{r['history'][k][e]:.5f}" for k in keys])
    with open(RESULTS_DIR / "exp03c_init_gradients.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["arm", "train_shots", "seed", "n_live_params", "signal_rms", "snr_first_step"])
        for r in runs:
            g = r["init"]
            out.writerow([r["arm"], r["train_shots"] or "exact", r["seed"], g["n_live_params"],
                          f"{g['signal_rms']:.6e}", "" if g["snr"] is None else f"{g['snr']:.4f}"])


def print_summary(agg, comparisons, sizes) -> None:
    print("\nOutput RMS at random weights (no training): median / mean / 95th percentile")
    for arm in ARMS:
        s = sizes[arm]
        print(f"  {ARM_TITLES[arm]:26s} {s['median']:.4f} / {s['mean']:.4f} / {s['p95']:.4f}")
    print(f"\nEpoch {EPOCHS}, 16-shot readout")
    for e in agg:
        print(f"  shots {e['train_shots'] or 'exact':<6}{ARM_TITLES[e['arm']]:26s} acc {e['acc_16_mean']:.1%} ± {e['acc_16_std']:.1%}  "
              f"<75%: {e['n_below_75']:2d}/{e['n_seeds']}  loss {e['test_loss_mean']:.3f}  exact readout {e['acc_exact_mean']:.1%}  "
              f"local share {e['local_share_init_mean']:.3f} -> {e['local_share_final_mean']:.3f}  SNR ep1 {e['snr_epoch1_mean']:.2f} -> ep{EPOCHS} {e['snr_mean']:.2f}  live {e['n_live_params']}")
    print("\nPaired differences, mean [95% CI] (seeds first higher)")
    for e in comparisons:
        r, l = e["acc_16"], e["test_loss"]
        print(f"  {e['label']:27s} shots {e['train_shots'] or 'exact':<6} acc {100 * r['mean']:+5.1f} [{100 * r['ci95'][0]:+.1f}, {100 * r['ci95'][1]:+.1f}] "
              f"({r['n_first_higher']}/{len(SEEDS[e['train_shots']])})  loss {l['mean']:+.3f} [{l['ci95'][0]:+.3f}, {l['ci95'][1]:+.3f}]")


def main() -> None:
    start = time.perf_counter()
    X_train, *_ = load_moons()
    report = validate(X_train)
    worst = max(v for errors in report.values() for v in errors.values())
    print(f"Simulator validated (worst error {worst:.1e}, {time.perf_counter() - start:.0f}s)", flush=True)
    if "--validate-only" in sys.argv:
        return
    RESULTS_DIR.mkdir(exist_ok=True)
    metrics_path = RESULTS_DIR / "exp03c_metrics.json"
    saved = json.loads(metrics_path.read_text()) if "--analyze-only" in sys.argv else None
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        if saved:
            runs, sizes, wall = saved["runs"], saved["random_output_rms"], saved["config"]["wall_time_s"]
        else:
            jobs = [(arm, shots, s) for shots in TRAIN_SHOTS for s in SEEDS[shots] for arm in ARMS]
            sizes, runs = dict(zip(ARMS, pool.map(random_output_size, ARMS))), []
            for i, future in enumerate(as_completed([pool.submit(run_single, j) for j in jobs]), 1):
                runs.append(future.result())
                if i % 30 == 0:
                    print(f"[{i}/{len(jobs)}] {time.perf_counter() - start:.0f}s", flush=True)
            order = {j: i for i, j in enumerate(jobs)}
            runs.sort(key=lambda r: order[(r["arm"], r["train_shots"], r["seed"])])
            wall = time.perf_counter() - start
        for r, loc in zip(runs, pool.map(locality, [(r["arm"], r["seed"], r["final_weights"]) for r in runs])):
            r["locality"] = loc
        headstart = (saved or {}).get("headstart_test") or headstart_test(pool)
    agg, comparisons = aggregate(runs), compare(runs)
    summary = {
        "experiment": "exp03c_circuit_ablation",
        "config": {
            "n_qubits": N_QUBITS, "seeds": {s or "exact": list(v) for s, v in SEEDS.items()}, "epochs": EPOCHS,
            "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "optimizer": "adam",
            "circuits": {arm: [f"{k}{i}{'^-1' if inv else ''}" for k, i, inv in schedule(arm)] for arm in ARMS},
            "init_a": INIT_OUTPUT_SCALE, "init_b": 0.0, "dtype": "complex64",
            "wall_time_s": wall,
        },
        "validation": report, "random_output_rms": sizes, "aggregate": agg,
        "paired_comparisons": comparisons, "headstart_test": headstart, "runs": runs,
    }
    with open(metrics_path, "w") as f:
        json.dump(summary, f)
    write_logs(runs)
    plot_summary(runs, comparisons, RESULTS_DIR / "exp03c_summary.png")
    print_summary(agg, comparisons, sizes)
    print(f"\nHead-start test (new seeds, 16 shots, epoch {EPOCHS})")
    for name, g in headstart["groups"].items():
        print(f"  {name:34s} acc {g['mean']:.1%} ± {g['std']:.1%}  <75%: {g['n_below_75']}/{HEADSTART_RUNS}")
    for name in ("local_minus_scrambled", "mirrored_minus_palindrome_scrambled"):
        r = headstart[name]
        print(f"  {name:36s} {100 * r['mean']:+.1f} [{100 * r['ci95'][0]:+.1f}, {100 * r['ci95'][1]:+.1f}] points")
    print(f"\nWall time {time.perf_counter() - start:.0f}s; outputs in results/exp03c_*")


if __name__ == "__main__":
    main()
