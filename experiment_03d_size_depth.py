#!/usr/bin/env python3
"""Experiment 03d - Does the mirrored circuit's few-shot advantage hold at other sizes?

Experiment 3c (10 qubits, 6 rotation layers, 16 shots) found that a circuit with few CNOT
rings whose second half inverts the first beats both the standard circuit and a matched
circuit without the inversion. This script repeats the comparison at other qubit counts and
depths, with new seeds and random starts. With L rotation layers R (3 L n parameters) and
"ring h" a ring of n CNOTs with range h:

  standard   R 1 R 2 ... R L                                   L rings
  matched    R 1 R ... k R   R k R ... 1 R      k = L/2 - 1    L - 2 rings, not inverted
  mirrored   R 1 R ... k R   R k^-1 R ... 1^-1 R               L - 2 rings, second half inverted

Conditions: 6, 8, 10, 12 qubits at 6 layers, and 4, 6, 8 layers at 10 qubits. The condition
with 10 qubits and 6 layers repeats Experiment 3c on new seeds.

Predictions written before the sweep
------------------------------------
  Replication: at 10 qubits and 6 layers, mirrored beats matched and standard clearly.
  Size:  no clear advantage at 6 qubits (Experiment 5 found none there), a clear one at 10
         and at 12 qubits.
  Depth: at 8 layers (60 CNOTs, 3 rings per half) the advantage over matched disappears, as
         for the 60-CNOT mirrored circuit of Experiment 3c. At 4 layers it is smaller than at
         6, because the other circuits scramble less.

Main metric: accuracy at epoch 15 of 16-shot training with 16-shot readout, 20 seeds, paired
differences with uncorrected 95% t intervals. Exact training with 16-shot readout (10 seeds)
separates resistance to shot noise from other effects. "Local share" is the squared weight of
the back-evolved observable Z_0 on Pauli strings that involve at most 3 qubits; its value for
a fully scrambled circuit depends on n and is reported next to it.

Usage: python experiment_03d_size_depth.py [--validate-only | --analyze-only]
--validate-only checks the simulator against PennyLane and times single runs.
--analyze-only recomputes statistics and the figure from the saved runs.
Outputs in results/: exp03d_summary.png, exp03d_metrics.json, exp03d_epoch_log.csv,
exp03d_init_gradients.csv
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
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_SEED = 42
CONDITIONS = ((6, 6), (8, 6), (10, 6), (12, 6), (10, 4), (10, 8))  # (qubits, rotation layers)
REFERENCE = (10, 6)
TRAIN_SHOTS = (16, 0)  # 0 = exact
SEEDS = {16: tuple(range(62, 82)), 0: tuple(range(62, 72))}  # not used in Experiments 3-3c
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
def load_moons(n: int):
    """Same split and scaling as Experiments 1-5, features tiled over the qubits."""
    X, y = make_moons(n_samples=240, noise=0.15, random_state=DATA_SEED)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, random_state=DATA_SEED, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    idx = [i % 2 for i in range(n)]

    def tensor(a):
        return torch.from_numpy(a.astype(np.float32))

    return (
        tensor(scaler.transform(X_train))[:, idx],
        tensor(y_train),
        tensor(scaler.transform(X_test))[:, idx],
        tensor(y_test),
    )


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


class ForwardSimulator(TwoSidedSimulator):
    """Same values, faster above 10 qubits: the basis states run through the circuit.

    After each rotation layer the states X, Z and ZX psi (for every wire) join the set that
    runs through the remaining gates. The CNOTs after the last rotation layer are moved into
    the observable, which turns Z_0 into a product of Z on a few wires; only the last-layer
    gates on those wires matter.
    """

    def __init__(self, arm: str, n: int, layers: int):
        super().__init__(arm, n, layers)
        self.groups = [range(i, min(i + 6, n)) for i in range(0, n, 6)]
        self.last = max(i for i, op in enumerate(self.ops) if op[0] == "rot")
        diagonal = self.sign[0, 0]  # Z_0
        for _, idx, inverse in reversed(self.ops[self.last + 1 :]):
            diagonal = diagonal[self.rings[(idx, not inverse)]]
        self.plus = torch.nonzero(diagonal > 0).flatten()  # outcomes that count as +1
        self.support = [q for q in range(n) if not torch.equal(diagonal[self.flip[q]], diagonal)]

    def _apply(self, state, i: int, weights):
        """Apply operation i to states stored as columns, shape (2^n, rows)."""
        kind, idx, inverse = self.ops[i]
        if kind == "ring":
            return state.index_select(0, self.rings[(idx, inverse)])
        gates = self._gates(weights[idx], inverse)
        if i < self.last:
            return self._rotate_all(state.T, gates).T.contiguous()
        for q in self.support:
            s = state.reshape(2**q, 2, -1)
            s0, s1 = s[:, 0], s[:, 1]
            (u00, u01), (u10, u11) = gates[q]
            state = torch.stack([u00 * s0 + u01 * s1, u10 * s0 + u11 * s1], 1).reshape(state.shape)
        return state

    @torch.no_grad()
    def expvals_and_shifts(self, x: torch.Tensor, weights: torch.Tensor):
        n, batch, size = self.n, len(x), 2 ** (self.n - 1)
        state, blocks = self._embed(x).T.contiguous(), {}
        for i, op in enumerate(self.ops[: self.last + 1]):
            state = self._apply(state, i, weights)
            for key in blocks:
                blocks[key] = self._apply(blocks[key], i, weights)
            if op[0] == "rot":
                x_state = state[self.flip].transpose(0, 1)  # (2^n, n, batch)
                sign = self.sign[:, 0].T[:, :, None]
                basis = torch.stack([x_state, sign * state[:, None], sign * x_state], -1)
                blocks[op[1:]] = basis.reshape(2 * size, -1)
        out = torch.empty(tuple(weights.shape) + (2, batch))
        first = state.index_select(0, self.plus).T
        z = 2 * (first.real**2 + first.imag**2).sum(1) - 1
        first = first[None, :, None].expand(n, -1, -1, -1)
        for (idx, inverse), block in blocks.items():
            moved = block.index_select(0, self.plus).T.reshape(n, batch, 3, size)
            out[idx] = self._combine(first, moved, weights[idx], inverse)
        return z, out.reshape(-1, 2, batch)


def simulator(arm: str, n: int, layers: int) -> TwoSidedSimulator:
    return (ForwardSimulator if n > 10 else TwoSidedSimulator)(arm, n, layers)


# --------------------------------------------------------------- validation
def validate() -> Dict[str, Dict[str, float]]:
    """<Z_0>, gradients and shifted values vs. a gate-by-gate PennyLane circuit."""
    report, rng = {}, np.random.default_rng(0)
    for (n, layers), arm in product(CONDITIONS, ARMS):
        X = load_moons(n)[0]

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
        z, shifted = simulator(arm, n, layers).expvals_and_shifts(X[:3], w)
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
        report[f"{n}q {layers}l {arm}"] = {"max_value_error": err, "max_gradient_error": g_err}
        if max(err, g_err) >= VALIDATION_LIMIT:
            raise AssertionError(f"simulator check failed: {n} qubits, {layers} layers, {arm}: {err:.1e} {g_err:.1e}")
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


def run_single(job: Tuple[int, int, str, int, int]) -> Dict:
    n, layers, arm, shots, seed = job
    torch.set_num_threads(1)
    start = time.perf_counter()
    X_train, y_train, X_test, y_test = load_moons(n)
    sim, w = simulator(arm, n, layers), init_weights(n, layers, seed)
    a, b = torch.tensor(INIT_OUTPUT_SCALE), torch.tensor(0.0)
    train_seed = np.random.SeedSequence([seed, shots, n, layers, ARMS.index(arm)]).generate_state(3)[0]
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
        "qubits": n, "layers": layers, "arm": arm, "train_shots": shots, "seed": seed, "init": first_step, "local_share": share,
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
    n, layers = condition
    rows = [r for r in runs if (r["qubits"], r["layers"], r["arm"], r["train_shots"]) == (n, layers, arm, shots)]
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


def welch(a: np.ndarray, b: np.ndarray) -> Dict:
    """Difference of two independent means with a 95% Welch interval."""
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    dof = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    d, half = a.mean() - b.mean(), stats.t.ppf(0.975, dof) * math.sqrt(va + vb)
    return {"mean": float(d), "ci95": [float(d - half), float(d + half)]}


def aggregate(runs) -> List[Dict]:
    out = []
    for cond, shots, arm in product(CONDITIONS, TRAIN_SHOTS, ARMS):
        acc = values(runs, cond, arm, shots)
        entry = {"qubits": cond[0], "layers": cond[1], "arm": arm, "train_shots": shots, "n_seeds": len(acc)}
        entry["n_cnots"] = cond[0] * sum(op[0] == "ring" for op in schedule(arm, cond[1]))
        entry["n_below_75"] = int((acc < 0.75).sum())
        for key in ("acc_16", "acc_exact", "test_loss", "z_spread", "snr"):
            v = values(runs, cond, arm, shots, key)
            entry[f"{key}_mean"], entry[f"{key}_std"] = float(v.mean()), float(v.std())
        entry["scrambled_share"] = scrambled_share(cond[0])
        for tag in ("init", "final"):
            v = values(runs, cond, arm, shots, tag)
            entry[f"local_share_{tag}_mean"], entry[f"local_share_{tag}_median"] = float(v.mean()), float(np.median(v))
        out.append(entry)
    return out


def compare(runs) -> List[Dict]:
    out = []
    for cond, shots, (first, second) in product(CONDITIONS, TRAIN_SHOTS, COMPARISONS):
        d = values(runs, cond, first, shots) - values(runs, cond, second, shots)
        ref = values(runs, REFERENCE, first, shots) - values(runs, REFERENCE, second, shots)
        out.append({
            "qubits": cond[0], "layers": cond[1], "first": first, "second": second, "train_shots": shots,
            "acc_16": paired(d), "minus_reference": None if cond == REFERENCE else welch(d, ref),
        })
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
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.6), constrained_layout=True)
    panels = (
        ([c for c in CONDITIONS if c[1] == REFERENCE[1]], 0, "Qubits", "(a) By circuit size, 6 rotation layers"),
        (sorted(c for c in CONDITIONS if c[0] == REFERENCE[0]), 1, "Rotation layers", "(b) By depth, 10 qubits"),
    )
    for ax, (conds, axis, xlabel, title) in zip(axes[0], panels):
        for j, arm in enumerate(ARMS):
            v = [100 * values(runs, c, arm, 16) for c in conds]
            pos = np.arange(len(conds)) + 0.2 * (j - 1)
            for x0, acc in zip(pos, v):
                ax.scatter(x0 + np.linspace(-0.06, 0.06, len(acc)), np.sort(acc), color=COLORS[arm], s=14, alpha=0.4, lw=0)
            ax.plot(pos, [acc.mean() for acc in v], color=COLORS[arm], lw=2, marker=MARKERS[arm], ms=9, mec="white", label=ARM_TITLES[arm])
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([c[axis] for c in conds])
        ax.set_ylim(46, 95)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.set_ylabel("Test accuracy, 16 shots (%)")
        ax.legend(loc="lower left", fontsize=9.5)
    labels = [f"{n} qubits, {layers} layers" for n, layers in CONDITIONS]
    for ax, (first, second), title in zip(axes[1], COMPARISONS, ("(c) Mirrored minus matched", "(d) Mirrored minus standard")):
        ax.axvline(0, color="#666666", lw=1)
        ax.grid(axis="x", color="#e6e6e6")
        ax.grid(False, axis="y")
        for shots, color, marker, dy, label in (
            (16, "#222222", "o", -0.13, "16-shot training"), (0, "#8a8a8a", "D", 0.13, "exact training, 16-shot readout"),
        ):
            rows = [e["acc_16"] for e in comparisons if (e["first"], e["second"], e["train_shots"]) == (first, second, shots)]
            mean = 100 * np.array([r["mean"] for r in rows])
            ci = 100 * np.array([r["ci95"] for r in rows]).T
            ax.errorbar(mean, np.arange(len(rows)) + dy, xerr=[mean - ci[0], ci[1] - mean], color=color, marker=marker,
                        ls="none", ms=7, mec="white", capsize=4, elinewidth=1.8, label=label)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_ylim(len(labels) + 0.3, -0.5)
        ax.set_title(title + " (paired, 95% CI)")
        ax.set_xlabel("Accuracy difference (points)")
        ax.legend(loc="lower right", fontsize=9.5)
    fig.suptitle(
        f"Experiment 03d - Does the mirrored circuit's few-shot advantage hold at other sizes? "
        f"(no gate noise, random starts, {len(SEEDS[16])} seeds)", fontsize=12.5,
    )
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------- main
def write_logs(runs) -> None:
    keys = list(runs[0]["history"])
    ids = ["qubits", "layers", "arm", "train_shots", "seed"]
    with open(RESULTS_DIR / "exp03d_epoch_log.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(ids + ["epoch"] + keys)
        for r in runs:
            for e in range(EPOCHS):
                out.writerow([r[k] for k in ids] + [e + 1] + [f"{r['history'][k][e]:.5f}" for k in keys])
    with open(RESULTS_DIR / "exp03d_init_gradients.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(ids + ["n_live_params", "signal_rms", "snr_first_step", "local_share_init"])
        for r in runs:
            g = r["init"]
            out.writerow([r[k] for k in ids] + [g["n_live_params"], f"{g['signal_rms']:.6e}",
                         "" if g["snr"] is None else f"{g['snr']:.4f}", f"{r['local_share']['init']:.6f}"])


def print_summary(agg, comparisons) -> None:
    def interval(r):
        return f"{100 * r['mean']:+5.1f} [{100 * r['ci95'][0]:+.1f}, {100 * r['ci95'][1]:+.1f}]"

    print(f"\nEpoch {EPOCHS}, 16-shot readout (train_shots 0 = exact)")
    for e in agg:
        print(f"  {e['qubits']:2d}q {e['layers']}l shots {e['train_shots']:<3}{e['arm']:9s} {e['n_cnots']:3d} CNOTs  acc {e['acc_16_mean']:.1%} ± {e['acc_16_std']:.1%}  "
              f"<75%: {e['n_below_75']:2d}/{e['n_seeds']}  loss {e['test_loss_mean']:.3f}  exact readout {e['acc_exact_mean']:.1%}  SNR {e['snr_mean']:.2f}  "
              f"local share {e['local_share_init_median']:.4f} -> {e['local_share_final_median']:.4f} (median; scrambled {e['scrambled_share']:.4f})")
    print("\nPaired differences in points, mean [95% CI] (seeds first higher) | change vs. 10 qubits, 6 layers")
    for e in comparisons:
        ref = interval(e["minus_reference"]) if e["minus_reference"] else "-"
        print(f"  {e['qubits']:2d}q {e['layers']}l shots {e['train_shots']:<3}{e['first']} - {e['second']:9s} {interval(e['acc_16'])} "
              f"({e['acc_16']['n_first_higher']}/{len(SEEDS[e['train_shots']])}) | {ref}")


def main() -> None:
    start = time.perf_counter()
    metrics_path = RESULTS_DIR / "exp03d_metrics.json"
    if "--analyze-only" in sys.argv:
        saved = json.loads(metrics_path.read_text())
        runs, report, wall = saved["runs"], saved["validation"], saved["config"]["wall_time_s"]
    else:
        report = validate()
        worst = max(v for errors in report.values() for v in errors.values())
        print(f"Simulator validated (worst error {worst:.1e}, {time.perf_counter() - start:.0f}s)", flush=True)
        # Largest circuits first, so that no long run is left over at the end.
        jobs = [(n, layers, arm, shots, s) for shots in TRAIN_SHOTS for s in SEEDS[shots] for n, layers in CONDITIONS for arm in ARMS]
        with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
            if "--validate-only" in sys.argv:
                timed = [(n, layers, "standard", 16, 1) for n, layers in CONDITIONS]
                for job, r in zip(timed, pool.map(run_single, timed)):
                    print(f"  {job[0]} qubits, {job[1]} layers: {r['run_time_s']:.1f}s per run")
                return
            runs = []
            queue = sorted(jobs, key=lambda j: -(4 ** j[0]) * j[1])
            for i, future in enumerate(as_completed([pool.submit(run_single, j) for j in queue]), 1):
                runs.append(future.result())
                if i % 30 == 0:
                    print(f"[{i}/{len(jobs)}] {time.perf_counter() - start:.0f}s", flush=True)
        order = {j: i for i, j in enumerate(jobs)}
        runs.sort(key=lambda r: order[tuple(r[k] for k in ("qubits", "layers", "arm", "train_shots", "seed"))])
        wall = time.perf_counter() - start
    RESULTS_DIR.mkdir(exist_ok=True)
    agg, comparisons = aggregate(runs), compare(runs)
    summary = {
        "experiment": "exp03d_size_depth",
        "config": {
            "conditions_qubits_layers": CONDITIONS, "seeds": {s or "exact": list(v) for s, v in SEEDS.items()}, "epochs": EPOCHS,
            "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "optimizer": "adam",
            "circuits": {f"{layers} layers, {arm}": [f"{k}{i}{'^-1' if inv else ''}" for k, i, inv in schedule(arm, layers)]
                         for layers in sorted({c[1] for c in CONDITIONS}) for arm in ARMS},
            "init_a": INIT_OUTPUT_SCALE, "init_b": 0.0, "dtype": "complex64", "wall_time_s": wall,
        },
        "validation": report, "aggregate": agg, "paired_comparisons": comparisons, "runs": runs,
    }
    with open(metrics_path, "w") as f:
        json.dump(summary, f)
    write_logs(runs)
    plot_summary(runs, comparisons, RESULTS_DIR / "exp03d_summary.png")
    print_summary(agg, comparisons)
    print(f"\nWall time {time.perf_counter() - start:.0f}s; outputs in results/exp03d_*")


if __name__ == "__main__":
    main()
