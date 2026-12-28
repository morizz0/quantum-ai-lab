#!/usr/bin/env python3
"""Experiment 03e - Does a less scrambled start cause the mirrored circuit's advantage?

Experiments 3c and 3d: with 16 shots the mirrored circuit beats a matched circuit (same CNOT
ranges, second half not inverted), and it does so where its random starts are less scrambled.
That is a correlation. Here the scrambling of the start is set directly: from each random
start, the angles are changed slightly along the gradient of the local share (squared weight
of the back-evolved Z_0 on Pauli strings of at most 3 qubits) until it reaches a chosen value.
Circuit, seed, data order and shot-noise stream stay the same.

Starts (6 rotation layers, no gate noise)
  natural        the random start itself (10 qubits only)
  scrambled      local share of a fully scrambled circuit (0.35% at 10, 0.04% at 12 qubits)
  mid            1% at 10 qubits, 0.5% at 12 (about what mirrored random starts have)
  high           5% (10 qubits only)
  random_change  natural plus a random change of the same size as natural -> high (matched)
                 or natural -> scrambled (mirrored); control for changing angles at all

Predictions written before the sweep
------------------------------------
  Start matters:  within each circuit accuracy rises from scrambled to mid to high, and the
                  random change has no effect.
  Start explains the whole advantage:  at equal local share the two circuits do equally well.
                  Experiment 3c suggests this fails, with a gap left at the scrambled level.

Main metrics, 16-shot training and readout at epoch 15, paired by seed, uncorrected 95% t
intervals: (1) high minus scrambled within each circuit; (2) the gap mirrored minus matched at
equal local share, compared with the gap between natural starts. 20 new seeds at 10 qubits,
12 at 12 qubits (levels scrambled and mid only).

Added after seeing the results: the random change raised the accuracy of the matched circuit, so
runs with a set local share are also compared with the random change of the same size. And
``unscrambling_ease`` measures, from the scrambled starts at 10 qubits, how strongly the local
share reacts to the angles and how far the nearest 5% start is along its gradient.

Usage: python experiment_03e_start_scrambling.py [--validate-only | --analyze-only]
Outputs in results/: exp03e_summary.png, exp03e_metrics.json, exp03e_epoch_log.csv,
exp03e_starts.csv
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
LAYERS = 6
SHOTS = 16
SEEDS = {10: tuple(range(82, 102)), 12: tuple(range(82, 94))}  # not used before
LEVELS = {10: {"scrambled": None, "mid": 0.01, "high": 0.05}, 12: {"scrambled": None, "mid": 0.005}}  # None: fully scrambled
STARTS = {10: ("natural", "random_change", "scrambled", "mid", "high"), 12: ("scrambled", "mid")}
EPOCHS = 15
BATCH_SIZE = 32
LEARNING_RATE = 0.05
INIT_OUTPUT_SCALE = 5.0
VALIDATION_LIMIT = 1e-5
LOCAL_WEIGHT = 3  # Pauli strings on at most this many qubits count as local
STEP = 0.03  # RMS angle change (rad) of one step when setting the local share
SHARE_TOLERANCE = 0.02  # relative

ARMS = ("matched", "mirrored")
ARM_TITLES = {"matched": "matched, not inverted", "mirrored": "mirrored"}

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
    for (n, layers), arm in product([(n, LAYERS) for n in SEEDS], ARMS):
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


# --------------------------------------------------------- setting the start
def local_share(sim: TwoSidedSimulator, w: torch.Tensor) -> torch.Tensor:
    """Squared weight of U^dagger Z_0 U on Pauli strings of at most LOCAL_WEIGHT qubits."""
    n = sim.n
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
    c = c.reshape(-1)[torch.nonzero(weight <= LOCAL_WEIGHT).flatten()]
    return (c.real**2 + c.imag**2).sum()


def scrambled_share(n: int) -> float:
    """Local share of a fully scrambled circuit."""
    return sum(math.comb(n, k) * 3**k for k in range(LOCAL_WEIGHT + 1)) / 4**n


def set_local_share(sim, w: torch.Tensor, target: float) -> torch.Tensor:
    """Follow the gradient of log(local share) from w until the share equals the target."""
    def log_ratio(v):
        with torch.no_grad():
            return math.log(float(local_share(sim, v)) / target)

    gap = log_ratio(w)
    sign = -1.0 if gap > 0 else 1.0
    for _ in range(100):
        v = w.clone().requires_grad_(True)
        g = torch.autograd.grad(local_share(sim, v).log(), v)[0]
        move = sign * STEP * g / g.pow(2).mean().sqrt()
        new_gap = log_ratio(w + move)
        if gap * new_gap <= 0:
            break
        w, gap = w + move, new_gap
    else:
        raise RuntimeError("target local share not reached")
    low, high = (0.0, gap), (1.0, new_gap)  # the target lies between w and w + move
    for i in range(30):
        # Alternate interpolation and bisection.
        t = low[0] + (high[0] - low[0]) * (abs(low[1]) / (abs(low[1]) + abs(high[1])) if i % 2 == 0 else 0.5)
        r = log_ratio(w + t * move)
        if abs(r) < SHARE_TOLERANCE:
            return w + t * move
        low, high = ((t, r), high) if r * gap > 0 else (low, (t, r))
    raise RuntimeError("target local share not bracketed")


def make_starts(job: Tuple[int, str, int]) -> Dict[str, Dict]:
    """All starts of one circuit and seed, with their local share and RMS change (rad)."""
    n, arm, seed = job
    torch.set_num_threads(1)
    sim, natural = TwoSidedSimulator(arm, n, LAYERS), init_weights(n, LAYERS, seed)
    weights = {"natural": natural}
    for name, target in LEVELS[n].items():
        weights[name] = set_local_share(sim, natural, target or scrambled_share(n))
    if "random_change" in STARTS[n]:
        size = (weights["high" if arm == "matched" else "scrambled"] - natural).pow(2).mean().sqrt()
        noise = torch.randn(natural.shape, generator=torch.Generator().manual_seed(seed))
        weights["random_change"] = natural + size * noise / noise.pow(2).mean().sqrt()
    with torch.no_grad():
        return {
            name: {"weights": w, "local_share": float(local_share(sim, w)), "rms_change": float((w - natural).pow(2).mean().sqrt())}
            for name, w in weights.items()
        }


def unscrambling_ease(job: Tuple[str, int]) -> Dict[str, float]:
    """At a fully scrambled start: gradient norm of the local share, distance to a 5% start."""
    arm, seed = job
    torch.set_num_threads(1)
    sim = TwoSidedSimulator(arm, 10, LAYERS)
    w = set_local_share(sim, init_weights(10, LAYERS, seed), scrambled_share(10))
    v = w.clone().requires_grad_(True)
    g = torch.autograd.grad(local_share(sim, v), v)[0]
    return {"gradient_norm": float(g.norm()), "distance_to_high": float((set_local_share(sim, w, 0.05) - w).norm())}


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


def run_single(job: Tuple[int, str, str, int, Dict]) -> Dict:
    n, arm, start_name, seed, start_info = job
    layers, shots = LAYERS, SHOTS
    torch.set_num_threads(1)
    start = time.perf_counter()
    X_train, y_train, X_test, y_test = load_moons(n)
    sim, w = simulator(arm, n, layers), start_info["weights"].clone()
    matrix_sim = TwoSidedSimulator(arm, n, layers)
    a, b = torch.tensor(INIT_OUTPUT_SCALE), torch.tensor(0.0)
    train_seed = np.random.SeedSequence([seed, shots, n, layers, ARMS.index(arm)]).generate_state(3)[0]
    shot_gen = torch.Generator().manual_seed(int(train_seed))
    shuffle_gen = torch.Generator().manual_seed(seed)
    live = live_mask(sim, X_train, layers)

    optimizer = torch.optim.Adam([w, a, b], lr=LEARNING_RATE)
    history = {k: [] for k in ("test_loss", "acc_exact", "acc_16", "z_spread", "signal_rms", "snr", "local_share")}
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
                    "snr": math.sqrt(signal[0] / noise[0]),
                }
            w.grad = g.reshape(w.shape)
            optimizer.step()
        z = sim.expvals(X_test, w)
        logits = a * z + b
        history["test_loss"].append(float(F.binary_cross_entropy_with_logits(logits, y_test)))
        history["acc_exact"].append(float(((logits > 0) == (y_test > 0.5)).double().mean()))
        history["acc_16"].append(finite_shot_accuracy(z, y_test, float(a), float(b), 16))
        history["z_spread"].append(float(z.std(unbiased=False)))
        history["signal_rms"].append(math.sqrt(np.mean(signal)))
        history["snr"].append(math.sqrt(np.mean(signal) / np.mean(noise)))
        if n <= 10 or len(history["snr"]) == EPOCHS:  # slow at 12 qubits: last epoch only
            with torch.no_grad():
                history["local_share"].append(float(local_share(matrix_sim, w)))
        else:
            history["local_share"].append(None)
    return {
        "qubits": n, "arm": arm, "start": start_name, "seed": seed, "init": first_step,
        "start_local_share": start_info["local_share"], "start_rms_change": start_info["rms_change"],
        "history": {k: [None if v is None else round(v, 6) for v in h] for k, h in history.items()},
        "final_a": float(a), "final_b": float(b),
        "final_weights": [round(v, 4) for v in w.flatten().tolist()],
        "test_z": [round(v, 5) for v in z.tolist()],
        "run_time_s": time.perf_counter() - start,
    }


# --------------------------------------------------------------- statistics
def values(runs, n, arm, start, key="acc_16", epoch=EPOCHS) -> np.ndarray:
    rows = [r for r in runs if (r["qubits"], r["arm"], r["start"]) == (n, arm, start)]
    if key.startswith("start_"):
        return np.array([r[key] for r in rows])
    return np.array([r["history"][key][epoch - 1] for r in rows])


def paired(d: np.ndarray) -> Dict:
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    return {
        "mean": float(d.mean()),
        "ci95": [float(d.mean() - half), float(d.mean() + half)],
        "n_first_higher": int((d > 1e-12).sum()),
    }


def aggregate(runs) -> List[Dict]:
    out = []
    for n in SEEDS:
        for start, arm in product(STARTS[n], ARMS):
            acc = values(runs, n, arm, start)
            entry = {"qubits": n, "start": start, "arm": arm, "n_seeds": len(acc), "n_below_75": int((acc < 0.75).sum())}
            for key in ("acc_16", "acc_exact", "test_loss", "z_spread", "snr", "local_share"):
                v = values(runs, n, arm, start, key)
                entry[f"{key}_mean"], entry[f"{key}_std"] = float(v.mean()), float(v.std())
            for key in ("start_local_share", "start_rms_change"):
                v = values(runs, n, arm, start, key)
                entry[f"{key}_mean"], entry[f"{key}_median"] = float(v.mean()), float(np.median(v))
            out.append(entry)
    return out


def compare(runs) -> List[Dict]:
    """Effects of the start within each circuit, and of the circuit at each start."""
    out = []

    def add(n, kind, label, d):
        out.append({"qubits": n, "kind": kind, "label": label, "acc_16": paired(d)})

    for n in SEEDS:
        acc = {(arm, s): values(runs, n, arm, s) for arm in ARMS for s in STARTS[n]}
        gap = {s: acc["mirrored", s] - acc["matched", s] for s in STARTS[n]}
        for arm in ARMS:
            for level in [s for s in ("mid", "high") if s in STARTS[n]]:
                add(n, "start", f"{arm}: {level} - scrambled", acc[arm, level] - acc[arm, "scrambled"])
            if "natural" in STARTS[n]:
                add(n, "start", f"{arm}: random change - natural", acc[arm, "random_change"] - acc[arm, "natural"])
                same_size = "high" if arm == "matched" else "scrambled"
                add(n, "control", f"{arm}: {same_size} - random change", acc[arm, same_size] - acc[arm, "random_change"])
        for s in [s for s in STARTS[n] if s != "random_change"]:
            add(n, "circuit", f"mirrored - matched, {s} starts", gap[s])
        if "natural" in STARTS[n]:
            for level in LEVELS[n]:
                add(n, "closed", f"natural gap - gap at {level}", gap["natural"] - gap[level])
    return out


# ------------------------------------------------------------------- figure
COLORS = {"matched": "#257de0", "mirrored": "#f47230"}
MARKERS = {"matched": "v", "mirrored": "^"}


def plot_summary(runs, comparisons, path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
            "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y",
            "grid.color": "#e6e6e6", "legend.frameon": False, "text.color": "#222222",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.8), constrained_layout=True)
    for ax, n, title in ((axes[0, 0], 10, "(a) 10 qubits"), (axes[0, 1], 12, "(b) 12 qubits")):
        levels = list(LEVELS[n])
        extra = [s for s in ("natural", "random_change") if s in STARTS[n]]
        for j, arm in enumerate(ARMS):
            means = []
            for i, s in enumerate(levels + extra):
                v = 100 * values(runs, n, arm, s)
                x = i + (0.4 if s in extra else 0) + 0.22 * (j - 0.5)
                ax.scatter(x + np.linspace(-0.07, 0.07, len(v)), np.sort(v), color=COLORS[arm], s=16, alpha=0.45, lw=0)
                means.append((x, v.mean()))
            k = len(levels)
            ax.plot(*zip(*means[:k]), color=COLORS[arm], lw=2, marker=MARKERS[arm], ms=9, mec="white", label=ARM_TITLES[arm])
            if extra:
                ax.plot(*zip(*means[k:]), color=COLORS[arm], ls="none", marker=MARKERS[arm], ms=9, mec="white")
        names = {"natural": "random\nstart", "random_change": "+ random\nchange"}
        ticks = [f"{100 * (LEVELS[n][s] or scrambled_share(n)):.2g}%" + ("\n(scrambled)" if s == "scrambled" else "") for s in levels]
        ax.set_xticks([i + (0.4 if s in extra else 0) for i, s in enumerate(levels + extra)])
        ax.set_xticklabels(ticks + [names[s] for s in extra])
        ax.set_xlabel("Local share of the start" + (" (right: not set)" if extra else ""))
        ax.set_ylim(46, 95)
        ax.set_title(title + ": accuracy after 16-shot training")
        ax.set_ylabel("Test accuracy, 16 shots (%)")
        ax.legend(loc="lower right", fontsize=9.5)
    ax = axes[1, 0]
    for arm, (s, ls) in product(ARMS, (("scrambled", "--"), ("high", "-"))):
        y = [np.median(values(runs, 10, arm, s, "start_local_share"))]
        y += [np.median(values(runs, 10, arm, s, "local_share", e)) for e in range(1, EPOCHS + 1)]
        ax.plot(range(EPOCHS + 1), 100 * np.array(y), color=COLORS[arm], ls=ls, lw=2, marker=MARKERS[arm], markevery=3, ms=7, mec="white",
                label=f"{arm}, {'5%' if s == 'high' else 'scrambled'} start")
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.03)
    ax.set_yticks([0.1, 1, 10])
    ax.set_yticklabels(["0.1", "1", "10"])
    ax.set_title("(c) Local share during training, 10 qubits (medians)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Local share (%, log scale)")
    ax.legend(loc="lower right", fontsize=9.5)
    ax = axes[1, 1]
    ax.axvline(0, color="#666666", lw=1)
    ax.grid(axis="x", color="#e6e6e6")
    ax.grid(False, axis="y")
    names = {
        "matched: high - scrambled": "matched, 5% − scrambled", "mirrored: high - scrambled": "mirrored, 5% − scrambled",
        "matched: mid - scrambled": "matched, 0.5% − scrambled", "mirrored: mid - scrambled": "mirrored, 0.5% − scrambled",
        "matched: random change - natural": "matched, random change", "mirrored: random change - natural": "mirrored, random change",
        "mirrored - matched, natural starts": "random starts", "mirrored - matched, scrambled starts": "both scrambled",
        "mirrored - matched, mid starts": "both 1%", "mirrored - matched, high starts": "both 5%",
    }
    rows = [e for e in comparisons if e["kind"] in ("start", "circuit") and not ("mid" in e["label"] and e["kind"] == "start" and e["qubits"] == 10)]
    rows.sort(key=lambda e: (e["kind"] != "start", e["qubits"]))
    for i, e in enumerate(rows):
        m, (lo, hi) = 100 * e["acc_16"]["mean"], 100 * np.array(e["acc_16"]["ci95"])
        start = e["kind"] == "start"
        ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], color="#222222" if start else "#8a8a8a", marker="o" if start else "D", ms=7, mec="white", capsize=4, elinewidth=1.8,
                    label=("effect of the start" if start else "mirrored − matched") if i in (0, sum(r["kind"] == "start" for r in rows)) else None)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{names[e['label']] if e['qubits'] == 10 else names[e['label']].replace('both 1%', 'both 0.5%')}, {e['qubits']}q" for e in rows], fontsize=9.5)
    ax.set_ylim(len(rows) + 1.3, -0.6)
    ax.set_title("(d) Paired differences, 95% CI")
    ax.set_xlabel("Accuracy difference (points)")
    ax.legend(loc="lower right", fontsize=9.5)
    fig.suptitle("Experiment 03e - Does a less scrambled start cause the mirrored circuit's advantage? (6 layers, no gate noise)", fontsize=12.5)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------- main
def write_logs(runs) -> None:
    keys, ids = list(runs[0]["history"]), ["qubits", "arm", "start", "seed"]
    with open(RESULTS_DIR / "exp03e_epoch_log.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(ids + ["epoch"] + keys)
        for r in runs:
            for e in range(EPOCHS):
                out.writerow([r[k] for k in ids] + [e + 1] + ["" if r["history"][k][e] is None else f"{r['history'][k][e]:.6f}" for k in keys])
    with open(RESULTS_DIR / "exp03e_starts.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(ids + ["local_share", "rms_change", "signal_rms", "snr_first_step"])
        for r in runs:
            out.writerow([r[k] for k in ids] + [f"{r['start_local_share']:.6f}", f"{r['start_rms_change']:.4f}",
                                                f"{r['init']['signal_rms']:.6e}", f"{r['init']['snr']:.4f}"])


def print_summary(agg, comparisons, ease) -> None:
    print(f"\nEpoch {EPOCHS}, 16-shot training and readout")
    for e in agg:
        print(f"  {e['qubits']:2d}q {e['start']:14s}{e['arm']:9s} acc {e['acc_16_mean']:.1%} ± {e['acc_16_std']:.1%}  <75%: {e['n_below_75']:2d}/{e['n_seeds']}  "
              f"loss {e['test_loss_mean']:.3f}  start share {e['start_local_share_mean']:.4f} (median {e['start_local_share_median']:.4f})  "
              f"angle change {e['start_rms_change_mean']:.3f} rad  final share {e['local_share_mean']:.3f}")
    print("\nPaired differences in points, mean [95% CI] (seeds > 0)")
    for e in comparisons:
        r = e["acc_16"]
        print(f"  {e['qubits']:2d}q {e['label']:40s} {100 * r['mean']:+5.1f} [{100 * r['ci95'][0]:+.1f}, {100 * r['ci95'][1]:+.1f}] ({r['n_first_higher']}/{len(SEEDS[e['qubits']])})")


    print("\nFrom scrambled starts at 10 qubits (medians; ratio mirrored / matched, Wilcoxon p)")
    for key in ("gradient_norm", "distance_to_high"):
        m, r = (np.array([e[key] for e in ease[arm]]) for arm in ARMS)
        print(f"  {key:17s} matched {np.median(m):.4f}, mirrored {np.median(r):.4f}, ratio {np.median(r / m):.2f}, p = {stats.wilcoxon(np.log(r / m)).pvalue:.1e}")


def main() -> None:
    start = time.perf_counter()
    metrics_path = RESULTS_DIR / "exp03e_metrics.json"
    if "--analyze-only" in sys.argv:
        saved = json.loads(metrics_path.read_text())
        runs, report, wall = saved["runs"], saved["validation"], saved["config"]["wall_time_s"]
        ease = saved.get("unscrambling_ease")
    else:
        report = validate()
        worst = max(v for errors in report.values() for v in errors.values())
        print(f"Simulator validated (worst error {worst:.1e}, {time.perf_counter() - start:.0f}s)", flush=True)
        if "--validate-only" in sys.argv:
            return
        starts = {}
        for n in SEEDS:
            keys = [(n, arm, s) for arm in ARMS for s in SEEDS[n]]
            # Setting a start at 12 qubits needs up to ~2 GB, so fewer processes there.
            with ProcessPoolExecutor(max_workers=N_WORKERS if n <= 10 else 3) as pool:
                starts.update(zip(keys, pool.map(make_starts, keys)))
            print(f"{n}-qubit starts ready, {time.perf_counter() - start:.0f}s", flush=True)
        jobs = [(n, arm, s, seed, starts[n, arm, seed][s]) for n in SEEDS for s in STARTS[n] for arm in ARMS for seed in SEEDS[n]]
        with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
            futures = {pool.submit(run_single, j): i for i, j in reversed(list(enumerate(jobs)))}
            done = {}
            for i, future in enumerate(as_completed(futures), 1):
                done[futures[future]] = future.result()
                if i % 20 == 0:
                    print(f"[{i}/{len(jobs)}] {time.perf_counter() - start:.0f}s", flush=True)
        runs, ease = [done[i] for i in range(len(jobs))], None
        wall = time.perf_counter() - start
    if ease is None:
        with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
            ease = {arm: list(pool.map(unscrambling_ease, [(arm, s) for s in SEEDS[10]])) for arm in ARMS}
    RESULTS_DIR.mkdir(exist_ok=True)
    agg, comparisons = aggregate(runs), compare(runs)
    summary = {
        "experiment": "exp03e_start_scrambling",
        "config": {
            "layers": LAYERS, "shots": SHOTS, "seeds": {str(n): list(s) for n, s in SEEDS.items()}, "epochs": EPOCHS,
            "target_local_share": {str(n): {k: v or scrambled_share(n) for k, v in lv.items()} for n, lv in LEVELS.items()},
            "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "optimizer": "adam",
            "circuits": {arm: [f"{k}{i}{'^-1' if inv else ''}" for k, i, inv in schedule(arm, LAYERS)] for arm in ARMS},
            "init_a": INIT_OUTPUT_SCALE, "init_b": 0.0, "dtype": "complex64", "wall_time_s": wall,
        },
        "validation": report, "aggregate": agg, "paired_comparisons": comparisons, "unscrambling_ease": ease, "runs": runs,
    }
    with open(metrics_path, "w") as f:
        json.dump(summary, f)
    write_logs(runs)
    plot_summary(runs, comparisons, RESULTS_DIR / "exp03e_summary.png")
    print_summary(agg, comparisons, ease)
    print(f"\nWall time {time.perf_counter() - start:.0f}s; outputs in results/exp03e_*")


if __name__ == "__main__":
    main()
