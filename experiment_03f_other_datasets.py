#!/usr/bin/env python3
"""Experiment 03f - Does the mirrored circuit's few-shot advantage hold on other data?

Experiments 3c-3e found on two moons that with 16 shots a mirrored circuit beats a matched
circuit (same CNOT ranges, second half not inverted) and the standard circuit, more so with
more qubits. This script repeats the comparison on three other binary datasets, with two moons
as a control on the same new seeds. Random starts, 6 rotation layers, no gate noise.

  moons    two moons; 2 features, repeated over the qubits (control)
  circles  two concentric circles; 2 features, repeated over the qubits
  cancer   breast cancer (scikit-learn, real); principal components, one per qubit
  digits   handwritten 3 vs. 8 (scikit-learn, real); principal components, one per qubit

Every dataset has 240 samples (120 per class), 144 for training and 96 for testing. The real
datasets are more than a change of labels: each qubit carries different information, so a
circuit that concentrates on few qubits could lose accuracy. More qubits also mean more
features there.

How the datasets were chosen: a pilot trained only the standard circuit with exact gradients
(10 qubits, seeds 1-3). All candidates were learnable (mean accuracy 90-100%); XOR (100%) and
digits 4 vs. 9 were left out as easier variants. The matched and mirrored circuits were not
run before this script was written.

Predictions written before the sweep
------------------------------------
  General:  at 10 qubits and 16 shots, mirrored beats matched and standard on each of the three
            new datasets.
  Size:     as on two moons, there is no clear advantage at 6 qubits.
  Shots:    with exact training the advantage is smaller than with 16 shots.
  If the advantage needs repeated features, it appears on circles but not on cancer and digits.

Main metric: accuracy at epoch 15 of 16-shot training with 16-shot readout, 20 seeds, paired by
seed, uncorrected 95% t intervals. "New data" is the mean over the three new datasets per seed.
Exact training (10 seeds) also uses 16-shot readout.

Usage: python experiment_03f_other_datasets.py [--validate-only | --analyze-only]
Outputs in results/: exp03f_summary.png, exp03f_metrics.json, exp03f_epoch_log.csv,
exp03f_init_gradients.csv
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
from itertools import product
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
from sklearn.datasets import load_breast_cancer, load_digits, make_circles, make_moons
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATA_SEED = 42
LAYERS = 6
DATASETS = ("moons", "circles", "cancer", "digits")
NEW_DATA = DATASETS[1:]
DATA_TITLES = {"moons": "Two moons (control)", "circles": "Circles", "cancer": "Breast cancer", "digits": "Digits 3 vs. 8"}
SIZES = (6, 8, 10)
CONDITIONS = tuple(product(DATASETS, SIZES))
TRAIN_SHOTS = (16, 0)  # 0 = exact
SEEDS = {16: tuple(range(102, 122)), 0: tuple(range(102, 112))}  # not used before
EPOCHS = 15
BATCH_SIZE = 32
LEARNING_RATE = 0.05
INIT_OUTPUT_SCALE = 5.0
VALIDATION_LIMIT = 1e-5
LOCAL_WEIGHT = 3  # Pauli strings on at most this many qubits count as local

ARMS = ("standard", "matched", "mirrored")
ARM_TITLES = {"standard": "standard", "matched": "matched, not inverted", "mirrored": "mirrored"}
COMPARISONS = (("mirrored", "matched"), ("mirrored", "standard"), ("matched", "standard"))

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


# --------------------------------------------------------------------- data
def load_data(name: str, n: int):
    """Fixed split; scaling and principal components are fitted on the training set only."""
    if name == "moons":  # same data as Experiments 1-5
        X, y = make_moons(n_samples=240, noise=0.15, random_state=DATA_SEED)
    elif name == "circles":
        X, y = make_circles(n_samples=240, noise=0.1, factor=0.5, random_state=DATA_SEED)
    else:
        if name == "cancer":
            X, y = load_breast_cancer(return_X_y=True)
        else:
            X, y = load_digits(return_X_y=True)
            X, y = X[(y == 3) | (y == 8)], (y[(y == 3) | (y == 8)] == 8).astype(int)
        rng = np.random.RandomState(DATA_SEED)
        idx = np.concatenate([rng.choice(np.flatnonzero(y == c), 120, replace=False) for c in (0, 1)])
        X, y = X[idx], y[idx]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=DATA_SEED, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    if X_train.shape[1] > 2:
        pca = PCA(n, random_state=DATA_SEED).fit(X_train)
        X_train, X_test = pca.transform(X_train), pca.transform(X_test)
        scaler = StandardScaler().fit(X_train)
        X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    idx = [i % X_train.shape[1] for i in range(n)]

    def tensor(a):
        return torch.from_numpy(a.astype(np.float32))

    return tensor(X_train)[:, idx], tensor(y_train), tensor(X_test)[:, idx], tensor(y_test)


def classical_reference() -> Dict[str, Dict[str, float]]:
    """Test accuracy of two classical models with default settings, on the same inputs."""
    out = {}
    for name, n in CONDITIONS:
        X_train, y_train, X_test, y_test = (t.numpy() for t in load_data(name, n))
        out[f"{name} {n}q"] = {
            label: float(model.fit(X_train, y_train).score(X_test, y_test))
            for label, model in (("logistic_regression", LogisticRegression()), ("rbf_svm", SVC()))
        }
    return out


# ----------------------------------------------------------------- circuits
def schedule(arm: str, layers: int) -> List[Tuple[str, int, bool]]:
    """Gate schedule as (kind, index, inverse); ring index l has CNOT range l + 1."""
    if arm == "standard":
        return [op for l in range(layers) for op in (("rot", l, False), ("ring", l, False))]
    half = layers // 2
    ops = [("rot", 0, False)]
    for l in range(half - 1):
        ops += [("ring", l, False), ("rot", l + 1, False)]
    ops.append(("rot", layers - 1, True))
    for l in reversed(range(half - 1)):
        ops += [("ring", l, arm == "mirrored"), ("rot", half + l, True)]
    return ops


def init_weights(n: int, layers: int, seed: int) -> torch.Tensor:
    """Uniform random angles, shared by the arms of a condition (recipe of Experiment 3)."""
    gen = torch.Generator().manual_seed(seed + 1000 * n)
    return torch.empty(layers, n, 3).uniform_(-np.pi, np.pi, generator=gen)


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
    """Exact <Z_0> and all +-pi/2 parameter-shifted values for a batch of inputs.

    Experiments 3b and 3c: states after each rotation layer times the remaining unitary.
    """

    def __init__(self, arm: str, n: int, layers: int):
        self.ops, self.n = schedule(arm, layers), n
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
        for q in range(self.n):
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

    def _combine(self, first, moved, angles, inverse: bool) -> torch.Tensor:
        """Shifted <Z_0> of one layer from its projected basis states I and (X, Z, ZX) psi."""
        n, batch, _, size = moved.shape
        shifted = self._gates(angles[:, None, None] + self.shifts, inverse)
        swap = shifted @ self._gates(angles, inverse).mH[:, None, None]  # (n, 3, 2, 2, 2)
        s00, s01, s10, s11 = swap.reshape(n, 6, 4).unbind(-1)  # in the basis (I, X, Z, ZX)
        coef = torch.stack([s00 + s11, s01 + s10, s00 - s11, s01 - s10], -1) / 2
        v = torch.cat([first, moved], 2).reshape(n * batch, 4, size)
        v = torch.cat([v.real, v.imag], 1)
        g = v @ v.mT  # real Gram matrix, (n * batch, 8, 8)
        gram_re = (g[:, :4, :4] + g[:, 4:, 4:]).reshape(n, batch, 16)
        gram_im = (g[:, :4, 4:] - g[:, 4:, :4]).reshape(n, batch, 16)
        pairs = (coef.conj()[..., :, None] * coef[..., None, :]).reshape(n, 6, 16)
        norm = pairs.real @ gram_re.mT - pairs.imag @ gram_im.mT  # (n, 6, batch)
        return (2 * norm - 1).reshape(n, 3, 2, batch)

    @torch.no_grad()
    def expvals_and_shifts(self, x: torch.Tensor, weights: torch.Tensor):
        """<Z_0>, shape (B,), and shifted values, shape (P, 2, B)."""
        n, batch, half = self.n, len(x), 2 ** (self.n - 1)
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
            x_state = state[:, self.flip].transpose(0, 1)  # (n, batch, 2^n)
            basis = torch.stack([x_state, self.sign * state, self.sign * x_state], 2)
            moved = (basis.reshape(-1, 2 * half) @ rest.T).reshape(n, batch, 3, half)
            first = (state @ rest.T)[None, :, None].expand(n, -1, -1, -1)
            out[idx] = self._combine(first, moved, weights[idx], inverse)
            rest = self._rotate_all(rest, gates.mT)
        return z, out.reshape(-1, 2, batch)


# --------------------------------------------------------------- validation
def validate() -> Dict[str, Dict[str, float]]:
    """<Z_0>, gradients and shifted values vs. a gate-by-gate PennyLane circuit."""
    report, rng = {}, np.random.default_rng(0)
    layers = LAYERS
    for (name, n), arm in product(CONDITIONS, ARMS):
        X = load_data(name, n)[0]

        @qml.qnode(qml.device("default.qubit", wires=n), interface="torch", diff_method="backprop")
        def circuit(x, w):
            qml.AngleEmbedding(x, wires=range(n), rotation="Y")
            for kind, idx, inverse in schedule(arm, layers):
                if kind == "rot":
                    for i in range(n):
                        gate = qml.adjoint(qml.Rot) if inverse else qml.Rot
                        gate(w[idx, i, 0], w[idx, i, 1], w[idx, i, 2], wires=i)
                else:
                    cnots = [(c, (c + idx % (n - 1) + 1) % n) for c in range(n)]
                    for wires in cnots[::-1] if inverse else cnots:
                        qml.CNOT(wires=wires)
            return qml.expval(qml.PauliZ(0))

        w = init_weights(n, layers, 42)
        z, shifted = TwoSidedSimulator(arm, n, layers).expvals_and_shifts(X[:3], w)
        ref = w.clone().requires_grad_(True)
        z_ref = circuit(X[:3], ref)
        g_ref = torch.autograd.grad(z_ref.sum(), ref)[0].flatten()
        g_err = float((g_ref - (shifted[:, 0] - shifted[:, 1]).sum(1) / 2).abs().max())
        err = float((z - z_ref).detach().abs().max())
        for _ in range(8):
            k, sign = int(rng.integers(w.numel())), int(rng.integers(2))
            ws = w.clone().flatten()
            ws[k] += math.pi / 2 * (1 - 2 * sign)
            err = max(err, float((circuit(X[:3], ws.reshape(w.shape)) - shifted[k, sign]).abs().max()))
        report[f"{name} {n}q {arm}"] = {"max_value_error": err, "max_gradient_error": g_err}
        if max(err, g_err) >= VALIDATION_LIMIT:
            raise AssertionError(f"simulator check failed: {name}, {n} qubits, {arm}: {err:.1e} {g_err:.1e}")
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


def live_mask(sim: TwoSidedSimulator, X: torch.Tensor, layers: int) -> torch.Tensor:
    """Parameters that can influence <Z_0> at all (generic angles, as in Exp. 3)."""
    w = torch.empty(layers, sim.n, 3).uniform_(
        -np.pi, np.pi, generator=torch.Generator().manual_seed(42)
    )
    _, s = sim.expvals_and_shifts(X[:8], w)
    return (s[:, 0] - s[:, 1]).abs().amax(1) > 1e-5


def run_single(job: Tuple[str, int, str, int, int]) -> Dict:
    name, n, arm, shots, seed = job
    layers = LAYERS
    torch.set_num_threads(1)
    start = time.perf_counter()
    X_train, y_train, X_test, y_test = load_data(name, n)
    sim, w = TwoSidedSimulator(arm, n, layers), init_weights(n, layers, seed)
    a, b = torch.tensor(INIT_OUTPUT_SCALE), torch.tensor(0.0)
    entropy = [seed, shots, n, layers, ARMS.index(arm)]  # two moons: same as Experiment 3d
    entropy += [DATASETS.index(name)] if name in NEW_DATA else []
    train_seed = np.random.SeedSequence(entropy).generate_state(3)[0]
    shot_gen = torch.Generator().manual_seed(int(train_seed))
    shuffle_gen = torch.Generator().manual_seed(seed)
    live = live_mask(sim, X_train, layers)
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
    share = {tag: local_share(arm, n, layers, v) for tag, v in (("init", init_weights(n, layers, seed)), ("final", w))}
    return {
        "dataset": name, "qubits": n, "arm": arm, "train_shots": shots, "seed": seed, "init": first_step, "local_share": share,
        "history": {k: [round(v, 6) for v in h] for k, h in history.items()},
        "final_a": float(a), "final_b": float(b),
        "final_weights": [round(v, 4) for v in w.flatten().tolist()],
        "test_z": [round(v, 5) for v in z.tolist()],
        "run_time_s": time.perf_counter() - start,
    }


# ----------------------------------------------------------------- locality
@torch.no_grad()
def local_share(arm: str, n: int, layers: int, w: torch.Tensor) -> float:
    """Squared Pauli weight of U^dagger Z_0 U on strings with at most LOCAL_WEIGHT qubits."""
    sim = TwoSidedSimulator(arm, n, layers)
    rest = torch.eye(2**n, dtype=torch.complex64)[: 2 ** (n - 1)]
    for kind, idx, inverse in reversed(sim.ops):
        if kind == "ring":
            rest = rest[:, sim.rings[(idx, not inverse)]]
        else:
            rest = sim._rotate_all(rest, sim._gates(w[idx], inverse).mT)
    c = 2 * (rest.conj().T @ rest) - torch.eye(2**n)
    c = c.reshape((2,) * (2 * n)).permute([k for q in range(n) for k in (q, q + n)])
    to_pauli = torch.tensor(
        [[1, 0, 0, 1], [0, 1, 1, 0], [0, 1j, -1j, 0], [1, 0, 0, -1]], dtype=torch.complex64
    ) / 2
    weight = torch.zeros(1, dtype=torch.uint8)
    for _ in range(n):  # contract the leading axis and append it
        c = (to_pauli @ c.reshape(4, -1)).T
        weight = (weight[:, None] + torch.tensor([0, 1, 1, 1], dtype=torch.uint8)).flatten()
    p = c.reshape(-1).abs() ** 2
    if abs(float(p.sum(dtype=torch.float64)) - 1) > 1e-4:
        raise AssertionError("Pauli weights do not sum to 1")
    return float(p[weight <= LOCAL_WEIGHT].sum(dtype=torch.float64))


def scrambled_share(n: int) -> float:
    """Local share of a fully scrambled circuit."""
    return sum(math.comb(n, k) * 3**k for k in range(LOCAL_WEIGHT + 1)) / 4**n


# --------------------------------------------------------------- statistics
def values(runs, condition, arm, shots, key="acc_16") -> np.ndarray:
    name, n = condition
    rows = [r for r in runs if (r["dataset"], r["qubits"], r["arm"], r["train_shots"]) == (name, n, arm, shots)]
    if key in ("init", "final"):
        return np.array([r["local_share"][key] for r in rows])
    return np.array([r["history"][key][-1] for r in rows])


def paired(d: np.ndarray) -> Dict:
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    return {
        "mean": float(d.mean()),
        "ci95": [float(d.mean() - half), float(d.mean() + half)],
        "n_first_higher": int((d > 1e-12).sum()),
    }


def aggregate(runs) -> List[Dict]:
    out = []
    for cond, shots, arm in product(CONDITIONS, TRAIN_SHOTS, ARMS):
        acc = values(runs, cond, arm, shots)
        entry = {"dataset": cond[0], "qubits": cond[1], "arm": arm, "train_shots": shots, "n_seeds": len(acc)}
        entry["n_cnots"] = cond[1] * sum(op[0] == "ring" for op in schedule(arm, LAYERS))
        entry["n_below_75"] = int((acc < 0.75).sum())
        for key in ("acc_16", "acc_exact", "test_loss", "z_spread", "snr"):
            v = values(runs, cond, arm, shots, key)
            entry[f"{key}_mean"], entry[f"{key}_std"] = float(v.mean()), float(v.std())
        entry["scrambled_share"] = scrambled_share(cond[1])
        for tag in ("init", "final"):
            v = values(runs, cond, arm, shots, tag)
            entry[f"local_share_{tag}_mean"], entry[f"local_share_{tag}_median"] = float(v.mean()), float(np.median(v))
        out.append(entry)
    return out


def compare(runs) -> List[Dict]:
    """Paired differences per dataset and size, and their mean over the three new datasets."""
    out = []
    for n, shots, (first, second) in product(SIZES, TRAIN_SHOTS, COMPARISONS):
        d = {name: values(runs, (name, n), first, shots) - values(runs, (name, n), second, shots) for name in DATASETS}
        d["new data"] = sum(d[name] for name in NEW_DATA) / len(NEW_DATA)
        for name, v in d.items():
            out.append({"dataset": name, "qubits": n, "first": first, "second": second, "train_shots": shots, "acc_16": paired(v)})
    return out


# ------------------------------------------------------------------- figure
COLORS = {"standard": "#00b894", "matched": "#257de0", "mirrored": "#f47230"}
MARKERS = {"standard": "o", "matched": "v", "mirrored": "^"}


def plot_summary(runs, comparisons, path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
            "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y",
            "grid.color": "#e6e6e6", "legend.frameon": False, "text.color": "#222222",
        }
    )
    fig = plt.figure(figsize=(14, 9.4), constrained_layout=True)
    grid = fig.add_gridspec(2, 4)
    for k, name in enumerate(DATASETS):
        ax = fig.add_subplot(grid[0, k])
        for j, arm in enumerate(ARMS):
            v = [100 * values(runs, (name, n), arm, 16) for n in SIZES]
            pos = np.arange(len(SIZES)) + 0.22 * (j - 1)
            for x0, acc in zip(pos, v):
                ax.scatter(x0 + np.linspace(-0.07, 0.07, len(acc)), np.sort(acc), color=COLORS[arm], s=13, alpha=0.4, lw=0)
            ax.plot(pos, [acc.mean() for acc in v], color=COLORS[arm], lw=2, marker=MARKERS[arm], ms=8.5, mec="white", label=ARM_TITLES[arm])
        ax.set_xticks(range(len(SIZES)))
        ax.set_xticklabels(SIZES)
        ax.set_ylim(46, 101)
        ax.set_xlabel("Qubits")
        ax.set_title(f"({'abcd'[k]}) {DATA_TITLES[name]}")
        if k == 0:
            ax.set_ylabel("Test accuracy, 16-shot training (%)")
            ax.legend(loc="lower left", fontsize=9.5)
    rows = [(name, n) for name in DATASETS + ("new data",) for n in SIZES]
    pos = [i + 0.6 * (i // len(SIZES)) for i in range(len(rows))]
    for k, (first, second) in enumerate(COMPARISONS[:2]):
        ax = fig.add_subplot(grid[1, 2 * k : 2 * k + 2])
        ax.axvline(0, color="#666666", lw=1)
        ax.grid(axis="x", color="#e6e6e6")
        ax.grid(False, axis="y")
        for shots, color, marker, dy, label in (
            (16, "#222222", "o", -0.15, "16-shot training"), (0, "#8a8a8a", "D", 0.15, "exact training, 16-shot readout"),
        ):
            found = {(e["dataset"], e["qubits"]): e["acc_16"] for e in comparisons if (e["first"], e["second"], e["train_shots"]) == (first, second, shots)}
            mean = 100 * np.array([found[r]["mean"] for r in rows])
            ci = 100 * np.array([found[r]["ci95"] for r in rows]).T
            ax.errorbar(mean, np.array(pos) + dy, xerr=[mean - ci[0], ci[1] - mean], color=color, marker=marker,
                        ls="none", ms=6.5, mec="white", capsize=3.5, elinewidth=1.7, label=label)
        ax.set_yticks(pos)
        short = {"moons": "moons", "circles": "circles", "cancer": "cancer", "digits": "digits", "new data": "mean of new data"}
        ax.set_yticklabels([f"{short[name]}, {n}q" for name, n in rows], fontsize=9.5)
        ax.set_ylim(pos[-1] + 2.6, -0.7)
        ax.set_title(f"({'ef'[k]}) {first.capitalize()} minus {second} (paired, 95% CI)")
        ax.set_xlabel("Accuracy difference (points)")
        ax.legend(loc="lower right", fontsize=9.5, ncol=2)
    fig.suptitle(
        f"Experiment 03f - Does the mirrored circuit's few-shot advantage hold on other data? "
        f"(6 layers, no gate noise, random starts, {len(SEEDS[16])} seeds)", fontsize=12.5,
    )
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------- main
def write_logs(runs) -> None:
    keys = list(runs[0]["history"])
    ids = ["dataset", "qubits", "arm", "train_shots", "seed"]
    with open(RESULTS_DIR / "exp03f_epoch_log.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(ids + ["epoch"] + keys)
        for r in runs:
            for e in range(EPOCHS):
                out.writerow([r[k] for k in ids] + [e + 1] + [f"{r['history'][k][e]:.5f}" for k in keys])
    with open(RESULTS_DIR / "exp03f_init_gradients.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(ids + ["n_live_params", "signal_rms", "snr_first_step", "local_share_init"])
        for r in runs:
            g = r["init"]
            out.writerow([r[k] for k in ids] + [g["n_live_params"], f"{g['signal_rms']:.6e}",
                         "" if g["snr"] is None else f"{g['snr']:.4f}", f"{r['local_share']['init']:.6f}"])


def print_summary(agg, comparisons, reference) -> None:
    def interval(r):
        return f"{100 * r['mean']:+5.1f} [{100 * r['ci95'][0]:+.1f}, {100 * r['ci95'][1]:+.1f}]"

    print(f"\nEpoch {EPOCHS}, 16-shot readout (train_shots 0 = exact)")
    for e in agg:
        print(f"  {e['dataset']:8s}{e['qubits']:2d}q shots {e['train_shots']:<3}{e['arm']:9s} {e['n_cnots']:3d} CNOTs  acc {e['acc_16_mean']:.1%} ± {e['acc_16_std']:.1%}  "
              f"<75%: {e['n_below_75']:2d}/{e['n_seeds']}  loss {e['test_loss_mean']:.3f}  exact readout {e['acc_exact_mean']:.1%}  SNR {e['snr_mean']:.2f}  "
              f"local share {e['local_share_init_median']:.4f} -> {e['local_share_final_median']:.4f} (median; scrambled {e['scrambled_share']:.4f})")
    print("\nPaired differences in points, mean [95% CI] (seeds first higher)")
    for e in comparisons:
        print(f"  {e['dataset']:9s}{e['qubits']:2d}q shots {e['train_shots']:<3}{e['first']} - {e['second']:9s} {interval(e['acc_16'])} "
              f"({e['acc_16']['n_first_higher']}/{len(SEEDS[e['train_shots']])})")
    print("\nClassical models on the same inputs (logistic regression, RBF SVM)")
    print("  " + "  ".join(f"{k}: {v['logistic_regression']:.1%}, {v['rbf_svm']:.1%}" for k, v in reference.items()))


def main() -> None:
    start = time.perf_counter()
    metrics_path = RESULTS_DIR / "exp03f_metrics.json"
    if "--analyze-only" in sys.argv:
        saved = json.loads(metrics_path.read_text())
        runs, report, wall = saved["runs"], saved["validation"], saved["config"]["wall_time_s"]
    else:
        report = validate()
        worst = max(v for errors in report.values() for v in errors.values())
        print(f"Simulator validated (worst error {worst:.1e}, {time.perf_counter() - start:.0f}s)", flush=True)
        # Largest circuits first, so that no long run is left over at the end.
        jobs = [(name, n, arm, shots, s) for shots in TRAIN_SHOTS for s in SEEDS[shots] for name, n in CONDITIONS for arm in ARMS]
        with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
            if "--validate-only" in sys.argv:
                timed = [(name, n, "standard", 16, 1) for name, n in CONDITIONS]
                for job, r in zip(timed, pool.map(run_single, timed)):
                    print(f"  {job[0]}, {job[1]} qubits: {r['run_time_s']:.1f}s per run")
                return
            runs = []
            queue = sorted(jobs, key=lambda j: -j[1])
            for i, future in enumerate(as_completed([pool.submit(run_single, j) for j in queue]), 1):
                runs.append(future.result())
                if i % 30 == 0:
                    print(f"[{i}/{len(jobs)}] {time.perf_counter() - start:.0f}s", flush=True)
        order = {j: i for i, j in enumerate(jobs)}
        runs.sort(key=lambda r: order[tuple(r[k] for k in ("dataset", "qubits", "arm", "train_shots", "seed"))])
        wall = time.perf_counter() - start
    RESULTS_DIR.mkdir(exist_ok=True)
    agg, comparisons, reference = aggregate(runs), compare(runs), classical_reference()
    summary = {
        "experiment": "exp03f_other_datasets",
        "config": {
            "conditions_dataset_qubits": CONDITIONS, "layers": LAYERS, "seeds": {s or "exact": list(v) for s, v in SEEDS.items()}, "epochs": EPOCHS,
            "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "optimizer": "adam",
            "circuits": {arm: [f"{k}{i}{'^-1' if inv else ''}" for k, i, inv in schedule(arm, LAYERS)] for arm in ARMS},
            "init_a": INIT_OUTPUT_SCALE, "init_b": 0.0, "dtype": "complex64", "wall_time_s": wall,
        },
        "validation": report, "classical_reference": reference, "aggregate": agg, "paired_comparisons": comparisons, "runs": runs,
    }
    with open(metrics_path, "w") as f:
        json.dump(summary, f)
    write_logs(runs)
    plot_summary(runs, comparisons, RESULTS_DIR / "exp03f_summary.png")
    print_summary(agg, comparisons, reference)
    print(f"\nWall time {time.perf_counter() - start:.0f}s; outputs in results/exp03f_*")


if __name__ == "__main__":
    main()
