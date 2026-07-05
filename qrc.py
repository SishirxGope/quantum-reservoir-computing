"""
qrc.py — Quantum Reservoir Computing
=====================================

Reservoir computing feeds a sequence into a fixed, high-dimensional dynamical
system (the "reservoir") and trains only a simple linear readout on the
reservoir's response. Here the reservoir is a *fixed, random, entangled* quantum
system (Fujii & Nakajima, 2017): its parameters are never trained, so there are
no quantum gradients and therefore no barren plateaus — only a closed-form
linear regression is fit.

Dynamics (density-matrix simulation), per input u_t in [0,1]:
  1. Reset qubit 0 and encode the input: qubit 0 -> RY(pi*u_t)|0>.
  2. Evolve under a fixed random transverse-field Ising unitary U = exp(-iH*tau).
  3. Read a bank of observables  <Z_i>, <Z_i Z_j>  as the feature vector x_t.
The quantum state is carried across timesteps, which is what gives the reservoir
its fading memory of past inputs.
"""

import numpy as np
from scipy.linalg import expm

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
RY = lambda th: np.array([[np.cos(th / 2), -np.sin(th / 2)],
                          [np.sin(th / 2), np.cos(th / 2)]], dtype=complex)


def _op(single, i, n):
    mats = [single if j == i else I2 for j in range(n)]
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


class QuantumReservoir:
    def __init__(self, n_qubits=5, dt=2.0, n_virtual=10, seed=0):
        self.n = n_qubits
        self.n_virtual = n_virtual          # time-multiplexed "virtual nodes" per input
        rng = np.random.default_rng(seed)
        # fixed random transverse-field Ising Hamiltonian (the frozen reservoir)
        Zs = [_op(Z, i, self.n) for i in range(self.n)]
        Xs = [_op(X, i, self.n) for i in range(self.n)]
        self.J = np.zeros((self.n, self.n))
        H = np.zeros((2 ** self.n, 2 ** self.n), dtype=complex)
        for i in range(self.n):
            H += rng.uniform(-1, 1) * Xs[i]
            for j in range(i + 1, self.n):
                Jij = rng.uniform(-1, 1)
                self.J[i, j] = self.J[j, i] = Jij
                H += Jij * (Zs[i] @ Zs[j])
        self.U_sub = expm(-1j * H * dt)      # one virtual-node evolution step

        # reset-qubit-0 Kraus operators
        p0 = np.array([[1, 0], [0, 0]], dtype=complex)
        p01 = np.array([[0, 1], [0, 0]], dtype=complex)
        self._K0 = np.kron(p0, np.eye(2 ** (self.n - 1)))
        self._K1 = np.kron(p01, np.eye(2 ** (self.n - 1)))
        # readout bank per virtual node: single-qubit <Z_i> AND pairwise <Z_i Z_j>.
        # The 2-qubit correlators supply genuine multiplicative nonlinearity.
        self._obs = [Zs[i] for i in range(self.n)]
        self._obs += [Zs[i] @ Zs[j] for i in range(self.n) for j in range(i + 1, self.n)]

    @property
    def n_features(self):
        return len(self._obs) * self.n_virtual

    def _inject(self, rho, u):
        rho = self._K0 @ rho @ self._K0.conj().T + self._K1 @ rho @ self._K1.conj().T
        Ry = np.kron(RY(np.pi * u), np.eye(2 ** (self.n - 1)))
        return Ry @ rho @ Ry.conj().T

    def run(self, u_seq):
        """Feature matrix: <Z_i> and <Z_i Z_j> read after each virtual node."""
        rho = np.zeros((2 ** self.n, 2 ** self.n), dtype=complex)
        rho[0, 0] = 1.0
        feats = np.zeros((len(u_seq), self.n_features))
        for t, u in enumerate(u_seq):
            rho = self._inject(rho, u)
            row = []
            for _ in range(self.n_virtual):
                rho = self.U_sub @ rho @ self.U_sub.conj().T     # evolve one node
                row.extend(np.real(np.trace(rho @ O)) for O in self._obs)
            feats[t] = row
        return feats


# ---------------------------------------------------------------------------
# Linear readout (ridge regression, closed form) — the only trained part
# ---------------------------------------------------------------------------
def ridge_fit(Phi, y, alpha=1e-3):
    Phi1 = np.hstack([Phi, np.ones((len(Phi), 1))])       # bias term
    A = Phi1.T @ Phi1 + alpha * np.eye(Phi1.shape[1])
    return np.linalg.solve(A, Phi1.T @ y)


def ridge_predict(Phi, w):
    return np.hstack([Phi, np.ones((len(Phi), 1))]) @ w


def nrmse(y, yhat):
    return float(np.sqrt(np.mean((y - yhat) ** 2)) / (np.std(y) + 1e-12))


def r2(y, yhat):
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return float(1 - ss_res / (ss_tot + 1e-12))
