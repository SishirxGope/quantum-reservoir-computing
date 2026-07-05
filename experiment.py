"""
experiment.py — main experiment for Project 14 (Quantum Reservoir Computing)
=============================================================================

Drive a fixed quantum reservoir with a random input sequence and train linear
readouts for (a) a nonlinear temporal task and (b) short-term memory recall.

Figures:
  fig1_reservoir.png    — the frozen random reservoir (coupling matrix)
  fig2_nonlinear_task.png — reservoir prediction vs target (needs memory+nonlinearity)
  fig3_memory_capacity.png — recall R^2 vs delay (fading memory) + total capacity
  fig4_comparison.png   — linear-on-raw-input vs reservoir on the nonlinear task

Run:  python experiment.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from qrc import QuantumReservoir, nrmse, r2

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})
HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 1
rng = np.random.default_rng(SEED)

T = 1000
WASHOUT = 100
u = rng.uniform(0, 1, size=T)                 # random input sequence


def split(Phi, y):
    tr = slice(WASHOUT, WASHOUT + (T - WASHOUT) * 2 // 3)
    te = slice(WASHOUT + (T - WASHOUT) * 2 // 3, T)
    return Phi[tr], y[tr], Phi[te], y[te]


def fit_eval(Ptr, ytr, Pte):
    """Standardized, cross-validated ridge readout (the only trained part)."""
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    model.fit(Ptr, ytr)
    return model.predict(Pte)


def main():
    res = QuantumReservoir(n_qubits=5, dt=1.0, n_virtual=8, seed=SEED)
    print(f"Reservoir: {res.n} qubits, {res.n_features} readout features (frozen).")
    Phi = res.run(u)

    # ---- Figure 1: the frozen reservoir coupling matrix ----
    fig1, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(res.J, cmap="RdBu", vmin=-1, vmax=1)
    ax.set_title("Figure 1 — The frozen reservoir\nrandom Ising couplings J_ij (never trained)")
    ax.set_xlabel("qubit j"); ax.set_ylabel("qubit i")
    fig1.colorbar(im, ax=ax, label="coupling strength")
    fig1.tight_layout()
    fig1.savefig(os.path.join(HERE, "fig1_reservoir.png"), dpi=120)

    # ---- Nonlinear temporal task: centered product (no linear component) ----
    # y_t = (u_{t-1}-0.5)(u_{t-2}-0.5): uncorrelated with each input alone, so a
    # linear model of the raw inputs cannot predict it; only true nonlinearity can.
    y_nl = np.zeros(T)
    for t in range(2, T):
        y_nl[t] = (u[t - 1] - 0.5) * (u[t - 2] - 0.5)
    Ptr, ytr, Pte, yte = split(Phi, y_nl)
    yhat = fit_eval(Ptr, ytr, Pte)
    task_nrmse = nrmse(yte, yhat)
    print(f"Nonlinear task  reservoir NRMSE: {task_nrmse:.4f}  (R^2 {r2(yte, yhat):.3f})")

    # baseline: linear readout on the raw input (and lags) instead of the reservoir
    raw = np.stack([u, np.concatenate([[0], u[:-1]]), np.concatenate([[0, 0], u[:-2]])], axis=1)
    Rtr, _, Rte, _ = split(raw, y_nl)
    yhat_raw = fit_eval(Rtr, ytr, Rte)
    raw_nrmse = nrmse(yte, yhat_raw)
    print(f"Nonlinear task  linear-on-raw NRMSE: {raw_nrmse:.4f}  (R^2 {r2(yte, yhat_raw):.3f})")

    # ---- Figure 2: prediction vs target ----
    fig2, ax = plt.subplots(figsize=(12, 5))
    ax.plot(yte, "k-", lw=2, label="target")
    ax.plot(yhat, "--", color="#d62728", lw=2, label=f"reservoir readout (NRMSE {task_nrmse:.2f})")
    ax.plot(yhat_raw, ":", color="#7f7f7f", lw=1.5, label=f"linear-on-raw (NRMSE {raw_nrmse:.2f})")
    ax.set_xlabel("test timestep"); ax.set_ylabel("y")
    ax.set_title("Figure 2 — Nonlinear temporal task  y_t = (u_{t-1}-0.5)(u_{t-2}-0.5)")
    ax.legend(); ax.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(os.path.join(HERE, "fig2_nonlinear_task.png"), dpi=120)

    # ---- Memory capacity: recall u_{t-d} ----
    print("\nMemory capacity (recall delayed inputs)...")
    delays = list(range(0, 12))
    mc = []
    for d in delays:
        y_d = np.concatenate([np.zeros(d), u[:T - d]]) if d > 0 else u.copy()
        Ptr, ytr, Pte, yte = split(Phi, y_d)
        mc.append(max(0.0, r2(yte, fit_eval(Ptr, ytr, Pte))))
    total_mc = float(np.sum(mc))
    print(f"  total memory capacity: {total_mc:.2f}")

    fig3, ax = plt.subplots(figsize=(9, 6))
    ax.bar(delays, mc, color="#1f77b4")
    ax.set_xlabel("delay d (recall u_{t-d})"); ax.set_ylabel("recall quality R^2")
    ax.set_title(f"Figure 3 — Fading memory: the reservoir remembers recent inputs\n"
                 f"total memory capacity = {total_mc:.2f}")
    ax.grid(alpha=0.3, axis="y")
    fig3.tight_layout()
    fig3.savefig(os.path.join(HERE, "fig3_memory_capacity.png"), dpi=120)

    # ---- Figure 4: comparison bar ----
    fig4, ax = plt.subplots(figsize=(8, 6))
    ax.bar(["linear on raw input", "quantum reservoir\n+ linear readout"],
           [raw_nrmse, task_nrmse], color=["#7f7f7f", "#d62728"])
    ax.set_ylabel("test NRMSE (lower = better)")
    ax.set_title("Figure 4 — The reservoir enables the nonlinear task\n(only the linear readout is trained — no quantum gradients)")
    for i, v in enumerate([raw_nrmse, task_nrmse]):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center")
    ax.grid(alpha=0.3, axis="y")
    fig4.tight_layout()
    fig4.savefig(os.path.join(HERE, "fig4_comparison.png"), dpi=120)

    with open(os.path.join(HERE, "results_summary.txt"), "w") as f:
        f.write(f"nonlinear_task_reservoir_NRMSE={task_nrmse:.4f}\n")
        f.write(f"nonlinear_task_raw_NRMSE={raw_nrmse:.4f}\n")
        f.write(f"total_memory_capacity={total_mc:.4f}\n")
    print(f"Saved 4 figures + results_summary.txt to {HERE}")


if __name__ == "__main__":
    main()
