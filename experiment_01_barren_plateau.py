#!/usr/bin/env python3
"""Experiment 01 - Barren plateaus: VQC vs. classical MLP on make_moons.

Sweeps a Variational Quantum Classifier (VQC) over 4, 8, and 12 qubits with
circuit depth 6 and compares it with a small classical MLP. The VQC uses
angle encoding followed by ``StronglyEntanglingLayers`` on the ``default.qubit``
simulator with the PyTorch interface. All variational weights are initialized
uniformly in [-pi, pi], the standard setup for barren-plateau studies.

For every qubit count the script logs:
  * train/test classification accuracy over 40 training epochs,
  * the average gradient magnitude and the variance of the gradients at
    initialization (before any optimizer step), averaged over several random
    initializations.

Outputs (written to results/):
  exp01_summary.png         side-by-side loss curves + initial gradient variance
  exp01_metrics.json        full summary of the sweep
  exp01_epoch_log.csv       per-epoch loss / accuracy for every model
  exp01_init_gradients.csv  gradient statistics for every initialization
"""

from __future__ import annotations

import csv
import json
import time
import warnings
from pathlib import Path
from typing import Callable, Dict, List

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
SEED = 42
QUBIT_COUNTS = (4, 8, 12)
DEPTH = 6
EPOCHS = 40
BATCH_SIZE = 32
LEARNING_RATE = 0.05
N_SAMPLES = 240
NOISE = 0.15
TEST_FRACTION = 0.4
N_GRAD_INITS = 8  # random initializations used to estimate gradient statistics
EVAL_BATCH_SIZE = 64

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
# Models
# ---------------------------------------------------------------------------
def build_vqc(n_qubits: int):
    """Create a QNode: angle encoding + strongly entangling layers -> <Z_0>."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return qml.expval(qml.PauliZ(0))

    return circuit


def sample_init_weights(n_qubits: int, depth: int, n_inits: int, seed: int):
    """Draw ``n_inits`` weight tensors of shape (depth, n_qubits, 3) in [-pi, pi]."""
    gen = torch.Generator().manual_seed(seed)
    return [
        torch.empty(depth, n_qubits, 3).uniform_(-np.pi, np.pi, generator=gen)
        for _ in range(n_inits)
    ]


def build_mlp() -> nn.Sequential:
    """Small classical baseline: 2 -> 16 -> 8 -> 1."""
    torch.manual_seed(SEED + 7)
    return nn.Sequential(
        nn.Linear(2, 16),
        nn.ReLU(),
        nn.Linear(16, 8),
        nn.ReLU(),
        nn.Linear(8, 1),
    )


# ---------------------------------------------------------------------------
# Gradient statistics at initialization
# ---------------------------------------------------------------------------
def vqc_gradient_stats(circuit, init_weights, X_train, y_train) -> List[Dict[str, float]]:
    """Loss, mean |grad| and variance of grads for each initial weight draw."""
    loss_fn = nn.BCEWithLogitsLoss()
    stats = []
    for init_index, w0 in enumerate(init_weights):
        weights = w0.clone().requires_grad_(True)
        logits = circuit(X_train, weights)
        loss = loss_fn(logits, y_train)
        grad = torch.autograd.grad(loss, weights)[0].detach().flatten()
        # float64 avoids precision loss when gradients are tiny (barren plateau)
        grad = grad.double().numpy()
        stats.append(
            {
                "init_index": init_index,
                "loss": float(loss.item()),
                "mean_abs_grad": float(np.mean(np.abs(grad))),
                "grad_variance": float(np.var(grad)),
            }
        )
    return stats


def mlp_gradient_stats(model: nn.Sequential, X_train, y_train) -> Dict[str, float]:
    """Loss, mean |grad| and variance of grads for the MLP at initialization."""
    loss_fn = nn.BCEWithLogitsLoss()
    model.zero_grad(set_to_none=True)
    logits = model(X_train).squeeze(-1)
    loss = loss_fn(logits, y_train)
    loss.backward()
    grad = torch.cat([p.grad.detach().flatten() for p in model.parameters()])
    grad = grad.double().numpy()
    model.zero_grad(set_to_none=True)
    return {
        "loss": float(loss.item()),
        "mean_abs_grad": float(np.mean(np.abs(grad))),
        "grad_variance": float(np.var(grad)),
    }


def aggregate_grad_stats(stats: List[Dict[str, float]]) -> Dict[str, float]:
    mean_abs = np.array([s["mean_abs_grad"] for s in stats])
    variance = np.array([s["grad_variance"] for s in stats])
    return {
        "init_mean_abs_grad": float(mean_abs.mean()),
        "init_mean_abs_grad_std": float(mean_abs.std(ddof=0)),
        "init_grad_variance": float(variance.mean()),
        "init_grad_variance_std": float(variance.std(ddof=0)),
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
):
    """Mini-batch Adam training loop shared by the VQC and the MLP."""
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(params, lr=lr)
    shuffle_gen = torch.Generator().manual_seed(seed)
    n_train = len(y_train)
    history = {
        "epoch": [],
        "train_loss": [],
        "train_accuracy": [],
        "test_loss": [],
        "test_accuracy": [],
    }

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

    return history, time.perf_counter() - start_time


# ---------------------------------------------------------------------------
# Experiment runs
# ---------------------------------------------------------------------------
def run_vqc(n_qubits: int, X_train, y_train, X_test, y_test) -> Dict:
    circuit = build_vqc(n_qubits)
    X_train_tiled = tile_features(X_train, n_qubits)
    X_test_tiled = tile_features(X_test, n_qubits)

    init_weights = sample_init_weights(
        n_qubits, DEPTH, N_GRAD_INITS, seed=SEED + 100 * n_qubits
    )
    grad_samples = vqc_gradient_stats(circuit, init_weights, X_train_tiled, y_train)

    # Train from the first stored initialization.
    weights = nn.Parameter(init_weights[0].clone())
    forward = lambda xb: circuit(xb, weights)  # noqa: E731
    history, elapsed = train_model(
        forward,
        [weights],
        X_train_tiled,
        y_train,
        X_test_tiled,
        y_test,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        seed=SEED,
    )

    run = {
        "model": "vqc",
        "n_qubits": n_qubits,
        "depth": DEPTH,
        "n_params": int(weights.numel()),
        "init_grad_samples": grad_samples,
        "history": history,
        "train_time_s": elapsed,
    }
    run.update(aggregate_grad_stats(grad_samples))
    return run


def run_mlp(X_train, y_train, X_test, y_test) -> Dict:
    model = build_mlp()
    grad_stat = mlp_gradient_stats(model, X_train, y_train)
    grad_samples = [{"init_index": 0, **grad_stat}]

    forward = lambda xb: model(xb).squeeze(-1)  # noqa: E731
    history, elapsed = train_model(
        forward,
        list(model.parameters()),
        X_train,
        y_train,
        X_test,
        y_test,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        seed=SEED,
    )

    run = {
        "model": "mlp",
        "n_qubits": None,
        "depth": None,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "init_grad_samples": grad_samples,
        "history": history,
        "train_time_s": elapsed,
    }
    run.update(aggregate_grad_stats(grad_samples))
    return run


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def plot_summary(vqc_runs: List[Dict], mlp_run: Dict, output_path: Path) -> None:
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
    colors = {4: "#1f77b4", 8: "#e67e22", 12: "#c0392b"}
    fig, (ax_loss, ax_grad) = plt.subplots(
        1, 2, figsize=(13.4, 5.2), dpi=150, constrained_layout=True
    )

    # (a) Loss curves ------------------------------------------------------
    for run in vqc_runs:
        n = run["n_qubits"]
        h = run["history"]
        ax_loss.plot(
            h["epoch"],
            h["train_loss"],
            color=colors[n],
            lw=2.2,
            label=f"VQC, {n} qubits ({run['n_params']} params)",
        )
    h_mlp = mlp_run["history"]
    ax_loss.plot(
        h_mlp["epoch"],
        h_mlp["train_loss"],
        color="#111111",
        lw=2.2,
        ls="--",
        label=f"Classical MLP ({mlp_run['n_params']} params)",
    )
    ax_loss.set_xlabel("Training epoch")
    ax_loss.set_ylabel("Training loss (binary cross-entropy)")
    ax_loss.set_title(f"(a) Training loss over {EPOCHS} epochs")
    ax_loss.set_xlim(1, EPOCHS)
    ax_loss.xaxis.set_major_locator(MultipleLocator(10))
    ax_loss.set_ylim(bottom=0.0)
    ax_loss.legend(loc="upper right", fontsize=9.5)

    # (b) Initial gradient statistics -------------------------------------
    ns = np.array([run["n_qubits"] for run in vqc_runs])
    var_mean = np.array([run["init_grad_variance"] for run in vqc_runs])
    var_std = np.array([run["init_grad_variance_std"] for run in vqc_runs])
    mag_mean = np.array([run["init_mean_abs_grad"] for run in vqc_runs])
    mag_std = np.array([run["init_mean_abs_grad_std"] for run in vqc_runs])

    ax_grad.errorbar(
        ns,
        var_mean,
        yerr=[np.minimum(var_std, 0.6 * var_mean), var_std],
        fmt="o-",
        color="#6a3d9a",
        lw=2.2,
        ms=8,
        capsize=4,
        label="Var(gradient) at initialization",
        zorder=3,
    )
    ax_grad.errorbar(
        ns,
        mag_mean,
        yerr=[np.minimum(mag_std, 0.6 * mag_mean), mag_std],
        fmt="s--",
        color="#2ca02c",
        lw=1.8,
        ms=7,
        capsize=4,
        label="Mean |gradient| at initialization",
        zorder=3,
    )
    for n, v in zip(ns, var_mean):
        ax_grad.annotate(
            f"{v:.2e}",
            xy=(n, v),
            xytext=(0, -17),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=9,
            color="#4b2c73",
        )
    ax_grad.set_yscale("log")
    ax_grad.set_ylim(bottom=min(var_mean.min(), mag_mean.min()) * 0.3, top=max(var_mean.max(), mag_mean.max()) * 3.0)
    ax_grad.set_xticks(ns)
    ax_grad.set_xticklabels([str(n) for n in ns])
    ax_grad.set_xlim(ns[0] - 1.0, ns[-1] + 1.0)
    ax_grad.set_xlabel("Number of qubits")
    ax_grad.set_ylabel("Gradient magnitude (log scale)")
    ax_grad.set_title(f"(b) Initial gradient statistics vs. qubit count (depth {DEPTH})")
    ax_grad.grid(True, which="both", alpha=0.22)
    ax_grad.legend(loc="lower left", fontsize=9.5)

    fig.suptitle(
        "Experiment 01 - VQC vs. classical MLP on make_moons "
        f"({EPOCHS} epochs, batch {BATCH_SIZE}, Adam lr {LEARNING_RATE})",
        fontsize=13,
    )
    fig.savefig(output_path, dpi=150, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Logging / reporting
# ---------------------------------------------------------------------------
def run_label(run: Dict) -> str:
    """Identifier used in the CSV logs (e.g. ``vqc-8`` or ``mlp``)."""
    return f"vqc-{run['n_qubits']}" if run["n_qubits"] else "mlp"


def write_epoch_log(vqc_runs: List[Dict], mlp_run: Dict, path: Path) -> None:
    fields = [
        "model",
        "n_qubits",
        "epoch",
        "train_loss",
        "train_accuracy",
        "test_loss",
        "test_accuracy",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in [*vqc_runs, mlp_run]:
            label = run_label(run)
            h = run["history"]
            for i, epoch in enumerate(h["epoch"]):
                writer.writerow(
                    {
                        "model": label,
                        "n_qubits": run["n_qubits"] if run["n_qubits"] else "",
                        "epoch": epoch,
                        "train_loss": f"{h['train_loss'][i]:.6f}",
                        "train_accuracy": f"{h['train_accuracy'][i]:.6f}",
                        "test_loss": f"{h['test_loss'][i]:.6f}",
                        "test_accuracy": f"{h['test_accuracy'][i]:.6f}",
                    }
                )


def write_init_gradients_log(vqc_runs: List[Dict], mlp_run: Dict, path: Path) -> None:
    fields = ["model", "n_qubits", "init_index", "loss", "mean_abs_grad", "grad_variance"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in [*vqc_runs, mlp_run]:
            label = run_label(run)
            for sample in run["init_grad_samples"]:
                writer.writerow(
                    {
                        "model": label,
                        "n_qubits": run["n_qubits"] if run["n_qubits"] else "",
                        "init_index": sample["init_index"],
                        "loss": f"{sample['loss']:.6f}",
                        "mean_abs_grad": f"{sample['mean_abs_grad']:.6e}",
                        "grad_variance": f"{sample['grad_variance']:.6e}",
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


def summary_row(run: Dict, model_label: str) -> List[str]:
    """One formatted row for the terminal summary table."""
    h = run["history"]
    return [
        model_label,
        str(run["n_qubits"]) if run["n_qubits"] else "-",
        str(run["n_params"]),
        f"{run['init_mean_abs_grad']:.2e}",
        f"{run['init_grad_variance']:.2e}",
        f"{h['test_loss'][-1]:.3f}",
        f"{h['train_accuracy'][-1]:.1%}",
        f"{h['test_accuracy'][-1]:.1%}",
        f"{run['train_time_s']:.2f}",
    ]


def print_summary(vqc_runs: List[Dict], mlp_run: Dict, n_train: int, n_test: int) -> None:
    print()
    print(
        f"Experiment 01 summary | depth {DEPTH} | {EPOCHS} epochs | batch {BATCH_SIZE} "
        f"| Adam lr {LEARNING_RATE} | {n_train} train / {n_test} test samples"
    )
    headers = [
        "Model",
        "Qubits",
        "Params",
        "Init mean|g|",
        "Init Var(g)",
        "Final test loss",
        "Train acc",
        "Test acc",
        "Time (s)",
    ]
    rows = [summary_row(run, "VQC") for run in vqc_runs]
    rows.append(summary_row(mlp_run, "MLP"))
    print_table(headers, rows)
    print()
    print(
        "Init mean|g| and Init Var(g) are measured on the full training set at "
        "initialization (before training).\n"
        f"VQC values are means over {N_GRAD_INITS} random initializations (weights "
        "uniform in [-pi, pi]); MLP values come from its single\n"
        "initialization. Var(g) is the variance of dLoss/dTheta across all trainable "
        "parameters. Accuracies come from one training run per model (seed "
        f"{SEED})."
    )
    print()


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

    vqc_runs: List[Dict] = []
    for n_qubits in QUBIT_COUNTS:
        print(f"Training VQC with {n_qubits:2d} qubits (depth {DEPTH}) ...", flush=True)
        run = run_vqc(n_qubits, X_train, y_train, X_test, y_test)
        vqc_runs.append(run)
        h = run["history"]
        print(
            f"  done in {run['train_time_s']:.1f}s | init mean|g|="
            f"{run['init_mean_abs_grad']:.2e} | init Var(g)="
            f"{run['init_grad_variance']:.2e} | test acc="
            f"{h['test_accuracy'][-1]:.1%}",
            flush=True,
        )

    print("Training classical MLP baseline ...", flush=True)
    mlp_run = run_mlp(X_train, y_train, X_test, y_test)
    h = mlp_run["history"]
    print(
        f"  done in {mlp_run['train_time_s']:.2f}s | test acc="
        f"{h['test_accuracy'][-1]:.1%}",
        flush=True,
    )

    figure_path = RESULTS_DIR / "exp01_summary.png"
    metrics_path = RESULTS_DIR / "exp01_metrics.json"
    epoch_log_path = RESULTS_DIR / "exp01_epoch_log.csv"
    grad_log_path = RESULTS_DIR / "exp01_init_gradients.csv"

    plot_summary(vqc_runs, mlp_run, figure_path)
    write_epoch_log(vqc_runs, mlp_run, epoch_log_path)
    write_init_gradients_log(vqc_runs, mlp_run, grad_log_path)

    summary = {
        "experiment": "exp01_barren_plateau",
        "config": {
            "seed": SEED,
            "qubit_counts": list(QUBIT_COUNTS),
            "depth": DEPTH,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "n_samples": N_SAMPLES,
            "noise": NOISE,
            "test_fraction": TEST_FRACTION,
            "n_grad_inits": N_GRAD_INITS,
            "n_train": n_train,
            "n_test": n_test,
            "simulator": "default.qubit",
            "interface": "torch",
            "diff_method": "backprop",
        },
        "vqc": vqc_runs,
        "mlp": mlp_run,
    }
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)

    print_summary(vqc_runs, mlp_run, n_train, n_test)
    print("Saved outputs:")
    for path in (figure_path, metrics_path, epoch_log_path, grad_log_path):
        print(f"  {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
