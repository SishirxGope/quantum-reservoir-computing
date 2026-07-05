# Quantum Reservoir Computing: Temporal Learning Without Training the Quantum Part

## Abstract
This project implements **quantum reservoir computing** (Fujii & Nakajima, 2017): a fixed, random, entangled quantum system processes a time series through its natural dynamics, and only a simple classical **linear readout** is trained on the measured observables. Because the quantum parameters are frozen, there are no quantum gradients and therefore **no barren plateaus** — the only training is a closed-form ridge regression. On a 5-qubit reservoir I measure two things: (1) a **short-term memory capacity** of ~5, quantifying how many past inputs the reservoir can linearly recall, and (2) a **nonlinear temporal task** — the centered product $(u_{t-1}-\tfrac12)(u_{t-2}-\tfrac12)$ — which the reservoir solves ($R^2 = 0.76$) while a linear model of the raw inputs cannot ($R^2 \approx 0$). The genuine multiplicative nonlinearity comes from reading two-qubit correlators $\langle Z_iZ_j\rangle$, not single-qubit expectations alone.

---

## 1. Introduction
Reservoir computing is a shortcut for learning on sequences. Instead of training a recurrent network — expensive and unstable — you fix a large random dynamical system (the *reservoir*), drive it with your input, and train only a linear map from the reservoir's state to the target. The reservoir's job is to nonlinearly mix the input's history into a high-dimensional representation that a linear readout can then slice.

A **quantum** reservoir uses the exponentially large state space of an entangled qubit register as that representation. Per input $u_t\in[0,1]$:

1. **Inject:** reset qubit 0 and encode the input, $R_Y(\pi u_t)|0\rangle$.
2. **Evolve:** apply a fixed random transverse-field Ising unitary $U = e^{-iH\,dt}$, sub-divided into several *virtual nodes* (time multiplexing) to read many features from few qubits.
3. **Read:** record $\langle Z_i\rangle$ and $\langle Z_iZ_j\rangle$ after each virtual node.

The quantum state is carried from one timestep to the next, which is what gives the reservoir a fading memory of past inputs. Nothing in the quantum circuit is ever trained.

---

## 2. Methodology
- **Reservoir:** 5 qubits; fixed random Ising Hamiltonian; evolution split into 8 virtual nodes; readout = single-qubit $\langle Z_i\rangle$ plus pairwise $\langle Z_iZ_j\rangle$ per node ⇒ 120 features.
- **Readout:** standardized `RidgeCV` (cross-validated regularization) — the sole trained component, fit in closed form.
- **Tasks:** short-term memory (recall $u_{t-d}$) and the centered product nonlinear task, on a random input sequence with a washout period discarded.

![Reservoir](fig1_reservoir.png)
*Figure 1: The frozen reservoir — a random symmetric Ising coupling matrix that is never trained.*

---

## 3. Results

### 3.1 A Nonlinear Task the Linear Baseline Cannot Do
![Nonlinear task](fig2_nonlinear_task.png)
*Figure 2: Target $y_t = (u_{t-1}-\tfrac12)(u_{t-2}-\tfrac12)$. The reservoir readout (red) tracks it closely (NRMSE 0.49, $R^2=0.76$); a linear model of the raw inputs (gray) is a flat line at zero (NRMSE 1.00, $R^2\approx0$) — the target is uncorrelated with each input individually, so only genuine nonlinearity can predict it.*

![Comparison](fig4_comparison.png)
*Figure 4: The reservoir enables the task; the linear-on-raw baseline fails outright. Only the linear readout was trained — no quantum gradients, no barren plateaus.*

### 3.2 Fading Memory
![Memory capacity](fig3_memory_capacity.png)
*Figure 3: Recall quality $R^2$ for reconstructing $u_{t-d}$ vs. delay. The reservoir recalls recent inputs well and forgets older ones smoothly — a fading memory. The total short-term memory capacity (sum over delays) is ~5, on the order of the qubit count.*

*Table 1: Summary.*
| Metric | Value |
| :--- | :---: |
| Nonlinear task, reservoir $R^2$ | 0.76 |
| Nonlinear task, linear-on-raw $R^2$ | ≈ 0 |
| Total short-term memory capacity | ~5 |
| Trained quantum parameters | **0** |

---

## 4. Discussion
The appeal of reservoir computing is stated in the parameter count: **zero** quantum parameters are trained. Everything that makes variational quantum models hard — vanishing gradients, barren plateaus (Project 02), unstable optimization — simply does not arise, because the quantum system is a fixed feature generator and the learning is a convex linear regression solved in one shot. This makes QRC one of the few quantum ML approaches whose trainability is guaranteed.

Building it honestly surfaced a real subtlety about *what* a quantum reservoir computes. With only single-qubit $\langle Z_i\rangle$ readouts, the reservoir has excellent **linear** memory (it can recall past inputs) but weak **multiplicative** nonlinearity — it failed the centered-product task, whose whole content is the interaction $u_{t-1}u_{t-2}$ with the linear parts removed. Adding two-qubit correlators $\langle Z_iZ_j\rangle$ to the readout fixed this: a two-qubit observable is intrinsically a product, so its expectation supplies exactly the multiplicative features the task needs. The lesson — that the readout observables, not just the reservoir dynamics, determine the accessible nonlinearity — is easy to miss and central to making QRC work.

The reservoir's nonlinearity is also **not universal**: it handles polynomial and product structure well but struggles with even-symmetric functions like $\sin(\pi u)$, whose representation the single-input encoding does not favor. That is the honest scope of a small fixed reservoir — it is a powerful but particular feature map, not an arbitrary function approximator.

QRC closes the intermediate tier as the counterpoint to the variational models before it: where Projects 02–04 trained the circuit and fought barren plateaus, this one freezes the circuit entirely and trains only a linear layer — trading expressive control for guaranteed, instant trainability.

---

## 5. How to Run
```bash
pip install scikit-learn scipy matplotlib numpy
python experiment.py
```
Runs in a few seconds and writes all four figures + `results_summary.txt`.

### File layout
| File | Contents |
| :--- | :--- |
| `qrc.py` | Fixed quantum reservoir (density-matrix dynamics, virtual nodes), ridge readout |
| `experiment.py` | Memory-capacity and nonlinear-task experiments, all figures |

---

## References
* Fujii, K., & Nakajima, K. (2017). Harnessing disordered-ensemble quantum dynamics for machine learning. *Physical Review Applied*, 8(2), 024030.
* Nakajima, K., Fujii, K., Negoro, M., Mitarai, K., & Kitagawa, M. (2019). Boosting computational power through spatial multiplexing in quantum reservoir processing. *Physical Review Applied*, 11(3), 034021.
* Jaeger, H., & Haas, H. (2004). Harnessing nonlinearity: Predicting chaotic systems and saving energy in wireless communication. *Science*, 304(5667), 78–80. *(classical reservoir computing)*
