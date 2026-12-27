#!/usr/bin/env python3
"""Experiment 02 - Identity-block initialization vs. standard initialization.

Tests whether identity-block initialization rescues trainability at 12 qubits
once the readout loss floor from Experiment 1 is removed by a trainable
affine output layer ``logit = a * <Z_0> + b`` (a initialized to 5.0, b to 0.0
in every run).

Two depth-6 circuit initializations are compared across 4, 8 and 12 qubits
on the same make_moons split as Experiment 1:

* ``standard``: ``StronglyEntanglingLayers`` of depth 6 with weights drawn
  uniformly in [-pi, pi] (the Experiment 1 circuit, now with the scaled
  readout).
* ``identity``: 3 entangling layers followed by their exact inverse, built
  as ``qml.adjoint(qml.StronglyEntanglingLayers)`` on a separate parameter
  tensor that starts equal to the first block. The 6-layer circuit is the
  identity at initialization; training can break the identity because both
  blocks stay independently trainable.

Every configuration (initialization x qubit count) is run with 3 random
seeds. One seed is one weight initialization and one 40-epoch training run.
Logged per run:
  * Init Var(g): variance of dLoss/dTheta across all quantum circuit
    parameters at initialization (a and b excluded), on the full training set,
  * final test loss and test accuracy after 40 epochs.

Outputs (written to results/):
  exp02_identity_blocks.png  2-panel comparison figure
  exp02_metrics.json         full summary of the sweep
  exp02_epoch_log.csv        per-epoch loss / accuracy / a / b for every run
  exp02_init_gradients.csv   initial gradient statistics for every run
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
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# The sweep runs several circuits in parallel worker processes, so keep each
# one single-threaded (avoids oversubscribing the 10-core M4).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# urllib3 (imported through PennyLane) warns about the system LibreSSL on macOS.
warnings.filterwarnings("ignore", message=".*urllib3 v2 only supports OpenSSL.*")

import matplotlib

matplotlib.use("Agg")  # headless, write straight to results/
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42  # data split seed (same split as Experiment 1)
TRAIN_SEEDS = (42, 43, 44)  # one initialization + one training run per seed
QUBIT_COUNTS = (4, 8, 12)
DEPTH = 6
BLOCK_LAYERS = DEPTH // 2  # identity block: 3 layers + 3 inverse layers
EPOCHS = 40
BATCH_SIZE = 32
LEARNING_RATE = 0.05
N_SAMPLES = 240
NOISE = 0.15
TEST_FRACTION = 0.4
EVAL_BATCH_SIZE = 64
INIT_OUTPUT_SCALE = 5.0  # trainable scalar a in logit = a * <Z_0> + b
INIT_OUTPUT_BIAS = 0.0  # trainable scalar b
INIT_CONFIGS = ("standard", "identity")
INIT_TITLES = {"standard": "Standard", "identity": "Identity block"}
N_WORKERS = min(6, os.cpu_count() or 1)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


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
def build_circuit(init: str, n_qubits: int):
    """Create a QNode that returns <Z_0> for the chosen initialization scheme.

    ``standard``: angle encoding + depth-6 ``StronglyEntanglingLayers``.
    ``identity``: angle encoding + 3 layers + the adjoint of a second 3-layer
    block. The two blocks have separate parameters so training can break the
    identity; at initialization the second block exactly inverts the first.
    """
    dev = qml.device("default.qubit", wires=n_qubits)
    wires = range(n_qubits)

    if init == "standard":

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
            qml.AngleEmbedding(inputs, wires=wires, rotation="Y")
            qml.StronglyEntanglingLayers(weights, wires=wires)
            return qml.expval(qml.PauliZ(0))

    elif init == "identity":

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(
            inputs: torch.Tensor, weights_a: torch.Tensor, weights_b: torch.Tensor
        ) -> torch.Tensor:
            qml.AngleEmbedding(inputs, wires=wires, rotation="Y")
            qml.StronglyEntanglingLayers(weights_a, wires=wires)
            qml.adjoint(qml.StronglyEntanglingLayers)(weights_b, wires=wires)
            return qml.expval(qml.PauliZ(0))

    else:
        raise ValueError(f"unknown initialization: {init!r}")

    return circuit


def sample_init_weights(init: str, n_qubits: int, seed: int) -> List[torch.Tensor]:
    """Draw initial circuit weights for one (configuration, qubit count, seed).

    Both configurations start from the same random (DEPTH, n, 3) draw in
    [-pi, pi]. ``standard`` keeps all 6 layers. ``identity`` keeps the first
    3 layers as the trainable block and starts the inverse block from an
    identical copy, so the second block cancels the first at initialization.
    """
    gen = torch.Generator().manual_seed(seed + 1000 * n_qubits)
    weights = torch.empty(DEPTH, n_qubits, 3).uniform_(-np.pi, np.pi, generator=gen)
    if init == "standard":
        return [weights]
    w_a = weights[:BLOCK_LAYERS].clone()
    return [w_a, w_a.clone()]


# ---------------------------------------------------------------------------
# Gradient statistics at initialization
# ---------------------------------------------------------------------------
def init_gradient_stats(
    circuit_output: Callable[[torch.Tensor], torch.Tensor],
    forward: Callable[[torch.Tensor], torch.Tensor],
    quantum_params: Sequence[torch.Tensor],
    X_train: torch.Tensor,
    y_train: torch.Tensor,
) -> Dict[str, float]:
    """Gradient statistics at initialization, measured on the full training set.

    Primary statistic ``grad_variance``: variance of dLoss/dTheta across the
    quantum circuit parameters for the actual training loss (logit = a*<Z0>+b,
    with a and b held at their initial values). a and b themselves are not
    included in the gradient vector.

    Secondary statistic ``output_grad_variance``: variance of
    d(mean <Z0>)/dTheta, i.e. the circuit sensitivity without the readout
    scale and loss weighting. It separates the plateau from readout effects.
    """
    loss_fn = nn.BCEWithLogitsLoss()
    logits = forward(X_train)
    loss = loss_fn(logits, y_train)
    loss_grads = torch.autograd.grad(loss, quantum_params)
    grad = torch.cat([g.detach().flatten() for g in loss_grads]).double().numpy()

    z = circuit_output(X_train)
    output_grads = torch.autograd.grad(z.mean(), quantum_params)
    out_grad = torch.cat([g.detach().flatten() for g in output_grads]).double().numpy()

    return {
        "loss": float(loss.item()),
        "mean_abs_grad": float(np.mean(np.abs(grad))),
        "grad_variance": float(np.var(grad)),
        "output_mean_abs_grad": float(np.mean(np.abs(out_grad))),
        "output_grad_variance": float(np.var(out_grad)),
    }


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(forward_fn: Callable[[torch.Tensor], torch.Tensor], X, y):
    """Return (BCE loss, accuracy) on a full dataset using batched forwards."""
    loss_fn = nn.BCEWithLogitsLoss()
    chunks = [
        forward_fn(X[i : i + EVAL_BATCH_SIZE]) for i in range(0, len(X), EVAL_BATCH_SIZE)
    ]
    logits = torch.cat(chunks).reshape(-1)
    loss = float(loss_fn(logits, y).item())
    accuracy = float(((logits > 0).float() == y).float().mean().item())
    return loss, accuracy


def train_model(
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    params,
    X_train,
    y_train,
    X_test,
    y_test,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    scalars: Optional[Dict[str, torch.Tensor]] = None,
):
    """Mini-batch Adam training loop shared by all configurations."""
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(params, lr=lr)
    shuffle_gen = torch.Generator().manual_seed(seed)
    n_train = len(y_train)
    history: Dict[str, List[float]] = {
        "epoch": [],
        "train_loss": [],
        "train_accuracy": [],
        "test_loss": [],
        "test_accuracy": [],
    }
    for name in scalars or {}:
        history[name] = []

    start_time = time.perf_counter()
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n_train, generator=shuffle_gen)
        running_loss, seen = 0.0, 0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            logits = forward_fn(X_train[idx])
            loss = loss_fn(logits, y_train[idx])
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(idx)
            seen += len(idx)

        _, train_acc = evaluate(forward_fn, X_train, y_train)
        test_loss, test_acc = evaluate(forward_fn, X_test, y_test)
        history["epoch"].append(epoch)
        history["train_loss"].append(running_loss / seen)
        history["train_accuracy"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_accuracy"].append(test_acc)
        for name, tensor in (scalars or {}).items():
            history[name].append(float(tensor.item()))

    return history, time.perf_counter() - start_time


# ---------------------------------------------------------------------------
# Single run (executed in worker processes)
# ---------------------------------------------------------------------------
def run_single(job: Tuple[str, int, int]) -> Dict:
    """Initialize, measure initial gradients, train and evaluate one run."""
    init, n_qubits, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_train, y_train, X_test, y_test = load_moons()
    X_train_tiled = tile_features(X_train, n_qubits)
    X_test_tiled = tile_features(X_test, n_qubits)

    circuit = build_circuit(init, n_qubits)
    init_weights = sample_init_weights(init, n_qubits, seed)
    quantum_params = [nn.Parameter(w.clone()) for w in init_weights]
    a = nn.Parameter(torch.tensor(INIT_OUTPUT_SCALE, dtype=torch.float32))
    b = nn.Parameter(torch.tensor(INIT_OUTPUT_BIAS, dtype=torch.float32))

    def circuit_output(xb: torch.Tensor) -> torch.Tensor:
        return circuit(xb, *quantum_params)

    def forward(xb: torch.Tensor) -> torch.Tensor:
        return a * circuit_output(xb) + b

    identity_check = None
    if init == "identity":
        # Self-check of the central premise: the inverse block cancels the
        # first block exactly at initialization, so <Z0> = cos(x0) on wire 0.
        with torch.no_grad():
            probe = X_train_tiled[:EVAL_BATCH_SIZE]
            z_probe = circuit_output(probe)
            max_dev = float((z_probe - torch.cos(probe[:, 0])).abs().max().item())
        if not torch.equal(quantum_params[0], quantum_params[1]):
            raise AssertionError("identity-block parameters must start equal")
        if max_dev >= 1e-5:
            raise AssertionError(
                f"identity-block circuit deviates from the identity at init: {max_dev:.2e}"
            )
        identity_check = {
            "blocks_equal_at_init": True,
            "max_abs_dev_from_cos_x0": max_dev,
        }

    grad_stat = init_gradient_stats(
        circuit_output, forward, quantum_params, X_train_tiled, y_train
    )

    history, elapsed = train_model(
        forward,
        [*quantum_params, a, b],
        X_train_tiled,
        y_train,
        X_test_tiled,
        y_test,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        seed=seed,
        scalars={"a": a, "b": b},
    )

    n_quantum_params = int(sum(p.numel() for p in quantum_params))
    return {
        "init": init,
        "n_qubits": n_qubits,
        "seed": seed,
        "depth": DEPTH,
        "block_layers": BLOCK_LAYERS if init == "identity" else None,
        "n_quantum_params": n_quantum_params,
        "n_params": n_quantum_params + 2,
        "init_grad": grad_stat,
        "identity_check": identity_check,
        "init_a": INIT_OUTPUT_SCALE,
        "init_b": INIT_OUTPUT_BIAS,
        "final_a": float(a.item()),
        "final_b": float(b.item()),
        "history": history,
        "train_time_s": elapsed,
    }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    """Population mean and standard deviation."""
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0))


def add_mean_std(entry: Dict, key: str, values: Sequence[float]) -> None:
    """Store ``<key>_mean`` and ``<key>_std`` (population std) in ``entry``."""
    mean, std = mean_std(values)
    entry[f"{key}_mean"] = mean
    entry[f"{key}_std"] = std


def aggregate_runs(runs: List[Dict]) -> List[Dict]:
    """Mean and std over seeds for every (initialization, qubit count) pair."""
    aggregates = []
    for n_qubits in QUBIT_COUNTS:
        for init in INIT_CONFIGS:
            group = sorted(
                (r for r in runs if r["init"] == init and r["n_qubits"] == n_qubits),
                key=lambda r: r["seed"],
            )
            entry = {
                "init": init,
                "n_qubits": n_qubits,
                "n_quantum_params": group[0]["n_quantum_params"],
                "n_seeds": len(group),
                "seeds": [r["seed"] for r in group],
            }
            add_mean_std(
                entry,
                "init_grad_variance",
                [r["init_grad"]["grad_variance"] for r in group],
            )
            add_mean_std(
                entry,
                "init_mean_abs_grad",
                [r["init_grad"]["mean_abs_grad"] for r in group],
            )
            add_mean_std(
                entry,
                "init_output_grad_variance",
                [r["init_grad"]["output_grad_variance"] for r in group],
            )
            add_mean_std(
                entry,
                "final_test_loss",
                [r["history"]["test_loss"][-1] for r in group],
            )
            add_mean_std(
                entry,
                "final_test_accuracy",
                [r["history"]["test_accuracy"][-1] for r in group],
            )
            add_mean_std(
                entry,
                "final_train_accuracy",
                [r["history"]["train_accuracy"][-1] for r in group],
            )
            add_mean_std(entry, "final_a", [r["final_a"] for r in group])
            aggregates.append(entry)
    return aggregates


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def plot_summary(runs: List[Dict], aggregates: List[Dict], output_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    colors = {"standard": "#c0392b", "identity": "#1b9e77"}
    markers = {"standard": "o", "identity": "s"}
    x_offsets = {"standard": -0.12, "identity": 0.12}
    labels = {
        "standard": f"Standard init (depth {DEPTH})",
        "identity": f"Identity block ({BLOCK_LAYERS} layers + {BLOCK_LAYERS} adjoint)",
    }

    fig, (ax_grad, ax_loss) = plt.subplots(
        1, 2, figsize=(13.4, 5.2), dpi=150, constrained_layout=True
    )
    agg_by_key = {(a["init"], a["n_qubits"]): a for a in aggregates}
    ns = np.array(QUBIT_COUNTS)
    n_seeds = len(TRAIN_SEEDS)

    # (a) Initial gradient variance vs. qubit count (log scale) ------------
    all_lows, all_highs = [], []
    for init in INIT_CONFIGS:
        mean = np.array(
            [agg_by_key[(init, n)]["init_grad_variance_mean"] for n in ns]
        )
        std = np.array(
            [agg_by_key[(init, n)]["init_grad_variance_std"] for n in ns]
        )
        low = np.minimum(std, 0.6 * mean)
        ax_grad.errorbar(
            ns + x_offsets[init],
            mean,
            yerr=[low, std],
            fmt=markers[init] + "-",
            color=colors[init],
            lw=2.2,
            ms=8,
            capsize=4,
            label=labels[init],
            zorder=3,
        )
        for x, v in zip(ns, mean):
            above = init == "identity"
            ax_grad.annotate(
                f"{v:.2e}",
                xy=(x + x_offsets[init], v),
                xytext=(0, 11 if above else -17),
                textcoords="offset points",
                ha="center",
                va="bottom" if above else "top",
                fontsize=9,
                color=colors[init],
            )
        all_lows.extend(mean - low)
        all_highs.extend(mean + std)

    # Vertical arrow with the identity-vs-standard gap at the largest size.
    n_max = QUBIT_COUNTS[-1]
    std_agg = agg_by_key[("standard", n_max)]
    id_agg = agg_by_key[("identity", n_max)]
    var_gap = (
        id_agg["init_grad_variance_mean"] / std_agg["init_grad_variance_mean"]
    )
    x_arrow = n_max + 0.42
    ax_grad.annotate(
        "",
        xy=(x_arrow, id_agg["init_grad_variance_mean"]),
        xytext=(x_arrow, std_agg["init_grad_variance_mean"]),
        arrowprops=dict(arrowstyle="<->", color="#444444", lw=1.3, shrinkA=2, shrinkB=2),
        zorder=2,
    )
    ax_grad.text(
        x_arrow + 0.10,
        math.sqrt(
            id_agg["init_grad_variance_mean"]
            * std_agg["init_grad_variance_mean"]
        ),
        f"{var_gap:.0f}x",
        ha="left",
        va="center",
        fontsize=9.5,
        color="#333333",
    )

    ax_grad.set_yscale("log")
    ax_grad.set_ylim(min(all_lows) * 0.35, max(all_highs) * 8.0)
    ax_grad.set_xticks(ns)
    ax_grad.set_xticklabels([str(n) for n in ns])
    ax_grad.set_xlim(ns[0] - 0.8, ns[-1] + 1.6)
    ax_grad.set_xlabel("Number of qubits")
    ax_grad.set_ylabel("Init Var(g) (log scale)")
    ax_grad.set_title(
        f"(a) Init Var(g) vs. qubit count (depth {DEPTH}, mean ± std, {n_seeds} seeds)"
    )
    ax_grad.grid(True, which="both", alpha=0.22)
    ax_grad.legend(loc="upper right", fontsize=9.3)

    # (b) Test loss curves at the largest qubit count ----------------------
    epochs = np.arange(1, EPOCHS + 1)
    floor = math.log(1.0 + math.exp(-1.0))
    ax_loss.axhline(
        floor,
        color="#555555",
        ls=":",
        lw=1.5,
        zorder=1,
        label=f"Experiment 1 loss floor ({floor:.3f})",
    )
    curve_tops = []
    for init in INIT_CONFIGS:
        curves = np.array(
            [
                r["history"]["test_loss"]
                for r in runs
                if r["init"] == init and r["n_qubits"] == n_max
            ]
        )
        mean = curves.mean(axis=0)
        std = curves.std(axis=0, ddof=0)
        ax_loss.plot(
            epochs,
            mean,
            color=colors[init],
            lw=2.2,
            label=labels[init],
            zorder=3,
        )
        ax_loss.fill_between(
            epochs, np.clip(mean - std, 0.0, None), mean + std,
            color=colors[init], alpha=0.16, lw=0, zorder=2,
        )
        curve_tops.append(float((mean + std).max()))

    ax_loss.set_ylim(0.0, max(curve_tops) * 1.20)
    ax_loss.set_xlim(1, EPOCHS)
    ax_loss.xaxis.set_major_locator(MultipleLocator(10))
    ax_loss.set_xlabel("Training epoch")
    ax_loss.set_ylabel("Test loss (binary cross-entropy)")
    ax_loss.set_title(
        f"(b) Test loss at {n_max} qubits (mean ± std, {n_seeds} seeds)"
    )
    ax_loss.legend(loc="upper right", fontsize=9.3)

    fig.suptitle(
        "Experiment 02 - Identity-block vs. standard initialization on make_moons "
        f"(logit = a<Z0> + b, a0 = {INIT_OUTPUT_SCALE:g}, b0 = {INIT_OUTPUT_BIAS:g}, "
        f"{n_seeds} seeds)",
        fontsize=13,
    )
    fig.savefig(output_path, dpi=150, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Logging / reporting
# ---------------------------------------------------------------------------
def write_epoch_log(runs: List[Dict], path: Path) -> None:
    fields = [
        "init",
        "n_qubits",
        "seed",
        "epoch",
        "train_loss",
        "train_accuracy",
        "test_loss",
        "test_accuracy",
        "a",
        "b",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            h = run["history"]
            for i, epoch in enumerate(h["epoch"]):
                writer.writerow(
                    {
                        "init": run["init"],
                        "n_qubits": run["n_qubits"],
                        "seed": run["seed"],
                        "epoch": epoch,
                        "train_loss": f"{h['train_loss'][i]:.6f}",
                        "train_accuracy": f"{h['train_accuracy'][i]:.6f}",
                        "test_loss": f"{h['test_loss'][i]:.6f}",
                        "test_accuracy": f"{h['test_accuracy'][i]:.6f}",
                        "a": f"{h['a'][i]:.6f}",
                        "b": f"{h['b'][i]:.6f}",
                    }
                )


def write_init_gradients_log(runs: List[Dict], path: Path) -> None:
    fields = [
        "init",
        "n_qubits",
        "seed",
        "loss",
        "mean_abs_grad",
        "grad_variance",
        "output_mean_abs_grad",
        "output_grad_variance",
        "a_init",
        "b_init",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            g = run["init_grad"]
            writer.writerow(
                {
                    "init": run["init"],
                    "n_qubits": run["n_qubits"],
                    "seed": run["seed"],
                    "loss": f"{g['loss']:.6f}",
                    "mean_abs_grad": f"{g['mean_abs_grad']:.6e}",
                    "grad_variance": f"{g['grad_variance']:.6e}",
                    "output_mean_abs_grad": f"{g['output_mean_abs_grad']:.6e}",
                    "output_grad_variance": f"{g['output_grad_variance']:.6e}",
                    "a_init": f"{run['init_a']:g}",
                    "b_init": f"{run['init_b']:g}",
                }
            )


def print_table(headers: List[str], rows: List[List[str]]) -> None:
    widths = [
        max(len(str(headers[i])), *(len(str(row[i])) for row in rows))
        for i in range(len(headers))
    ]
    separator = "-+-".join("-" * w for w in widths)

    def fmt(cells: List[str]) -> str:
        return " | ".join(
            str(c).ljust(w) if i == 0 else str(c).rjust(w)
            for i, (c, w) in enumerate(zip(cells, widths))
        )

    print(fmt(headers))
    print(separator)
    for row in rows:
        print(fmt(row))


def print_summary(
    runs: List[Dict], aggregates: List[Dict], n_train: int, n_test: int
) -> None:
    print()
    print(
        f"Experiment 02 summary | {len(TRAIN_SEEDS)} seeds per config | depth {DEPTH} "
        f"| {EPOCHS} epochs | batch {BATCH_SIZE} | Adam lr {LEARNING_RATE}"
    )
    print(
        f"| {n_train} train / {n_test} test samples | logit = a<Z0> + b "
        f"(a0 = {INIT_OUTPUT_SCALE:g}, b0 = {INIT_OUTPUT_BIAS:g})"
    )
    headers = [
        "Init",
        "Qubits",
        "Params",
        "Init mean|g|",
        "Init Var(g)",
        "Final test loss",
        "Test acc",
        "Final a",
    ]
    rows = []
    for agg in aggregates:
        rows.append(
            [
                INIT_TITLES[agg["init"]],
                str(agg["n_qubits"]),
                str(agg["n_quantum_params"]),
                f"{agg['init_mean_abs_grad_mean']:.2e} ± "
                f"{agg['init_mean_abs_grad_std']:.1e}",
                f"{agg['init_grad_variance_mean']:.2e} ± "
                f"{agg['init_grad_variance_std']:.1e}",
                f"{agg['final_test_loss_mean']:.3f} ± "
                f"{agg['final_test_loss_std']:.3f}",
                f"{agg['final_test_accuracy_mean']:.1%} ± "
                f"{agg['final_test_accuracy_std']:.1%}",
                f"{agg['final_a_mean']:.2f}",
            ]
        )
    print()
    print(f"Summary (mean ± std over {len(TRAIN_SEEDS)} seeds):")
    print_table(headers, rows)

    print()
    print("Per-seed results:")
    headers2 = [
        "Init",
        "Qubits",
        "Seed",
        "Init Var(g)",
        "Final test loss",
        "Test acc",
        "Final a",
        "Time (s)",
    ]
    rows2 = []
    for run in runs:
        h = run["history"]
        rows2.append(
            [
                INIT_TITLES[run["init"]],
                str(run["n_qubits"]),
                str(run["seed"]),
                f"{run['init_grad']['grad_variance']:.2e}",
                f"{h['test_loss'][-1]:.3f}",
                f"{h['test_accuracy'][-1]:.1%}",
                f"{run['final_a']:.2f}",
                f"{run['train_time_s']:.1f}",
            ]
        )
    print_table(headers2, rows2)

    print()
    print(
        "Init Var(g) is the variance of dLoss/dTheta over the quantum circuit\n"
        "parameters (18 per qubit; a and b excluded), measured on the full training\n"
        "set at initialization (a = 5, b = 0). Final test loss and accuracy are from\n"
        "the end of training (epoch 40). Time is per-run wall time with parallel jobs.\n"
        "The CSV/JSON logs also include output_grad_variance: variance of\n"
        "d(mean <Z0>)/dTheta at initialization, without the readout scale or loss weight."
    )
    checks = [
        r["identity_check"]["max_abs_dev_from_cos_x0"]
        for r in runs
        if r.get("identity_check")
    ]
    if checks:
        print()
        print(
            "Identity-block self-check at init: theta_B = theta_A for every identity\n"
            f"run and max |<Z0> - cos(x0)| = {max(checks):.1e} (threshold 1e-5)."
        )
    agg = {(a["init"], a["n_qubits"]): a for a in aggregates}
    n_max = QUBIT_COUNTS[-1]
    s, i = agg[("standard", n_max)], agg[("identity", n_max)]
    print()
    print(
        f"At {n_max} qubits (mean over {len(TRAIN_SEEDS)} seeds): identity-block init has "
        f"{i['init_grad_variance_mean'] / s['init_grad_variance_mean']:.0f}x higher "
        f"Init Var(g); final test loss {i['final_test_loss_mean']:.3f} vs "
        f"{s['final_test_loss_mean']:.3f}; test accuracy "
        f"{i['final_test_accuracy_mean']:.1%} vs {s['final_test_accuracy_mean']:.1%}."
    )
    print()


def log_finished_run(done: int, total: int, run: Dict) -> None:
    h = run["history"]
    print(
        f"[{done:2d}/{total}] {run['init']:8s} {run['n_qubits']:2d}q seed {run['seed']} | "
        f"init Var(g)={run['init_grad']['grad_variance']:.2e} | "
        f"test loss={h['test_loss'][-1]:.3f} | test acc={h['test_accuracy'][-1]:.1%} | "
        f"{run['train_time_s']:.1f}s",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_test, y_test = load_moons()
    n_train, n_test = len(y_train), len(y_test)
    print(f"Loaded make_moons: {n_train} train / {n_test} test samples (noise={NOISE})")
    n_jobs = len(INIT_CONFIGS) * len(QUBIT_COUNTS) * len(TRAIN_SEEDS)
    print(
        f"Running {n_jobs} jobs ({len(INIT_CONFIGS)} inits x {len(QUBIT_COUNTS)} qubit "
        f"counts x {len(TRAIN_SEEDS)} seeds) with {N_WORKERS} worker processes ...",
        flush=True,
    )

    # Largest circuits first so the worker pool finishes without a long tail.
    jobs = [
        (init, n_qubits, seed)
        for n_qubits in sorted(QUBIT_COUNTS, reverse=True)
        for init in INIT_CONFIGS
        for seed in TRAIN_SEEDS
    ]

    runs: List[Dict] = []
    start = time.perf_counter()
    if N_WORKERS > 1:
        with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
            futures = {pool.submit(run_single, job): job for job in jobs}
            for done, future in enumerate(as_completed(futures), start=1):
                run = future.result()
                runs.append(run)
                log_finished_run(done, n_jobs, run)
    else:
        for done, job in enumerate(jobs, start=1):
            run = run_single(job)
            runs.append(run)
            log_finished_run(done, n_jobs, run)
    wall_time = time.perf_counter() - start

    runs.sort(
        key=lambda r: (r["n_qubits"], INIT_CONFIGS.index(r["init"]), r["seed"])
    )
    aggregates = aggregate_runs(runs)

    figure_path = RESULTS_DIR / "exp02_identity_blocks.png"
    metrics_path = RESULTS_DIR / "exp02_metrics.json"
    epoch_log_path = RESULTS_DIR / "exp02_epoch_log.csv"
    grad_log_path = RESULTS_DIR / "exp02_init_gradients.csv"

    plot_summary(runs, aggregates, figure_path)
    write_epoch_log(runs, epoch_log_path)
    write_init_gradients_log(runs, grad_log_path)

    summary = {
        "experiment": "exp02_identity_blocks",
        "config": {
            "seed": SEED,
            "train_seeds": list(TRAIN_SEEDS),
            "qubit_counts": list(QUBIT_COUNTS),
            "depth": DEPTH,
            "block_layers": BLOCK_LAYERS,
            "init_configs": list(INIT_CONFIGS),
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "n_samples": N_SAMPLES,
            "noise": NOISE,
            "test_fraction": TEST_FRACTION,
            "init_output_scale": INIT_OUTPUT_SCALE,
            "init_output_bias": INIT_OUTPUT_BIAS,
            "n_train": n_train,
            "n_test": n_test,
            "simulator": "default.qubit",
            "interface": "torch",
            "diff_method": "backprop",
            "grad_variance_definition": (
                "variance of dLoss/dTheta over the quantum circuit parameters at "
                "initialization on the full training set (a and b excluded)"
            ),
            "wall_time_s": wall_time,
        },
        "aggregate": aggregates,
        "runs": runs,
    }
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)

    print_summary(runs, aggregates, n_train, n_test)
    print(f"Total wall time: {wall_time:.1f}s")
    print("Saved outputs:")
    for path in (figure_path, metrics_path, epoch_log_path, grad_log_path):
        print(f"  {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
