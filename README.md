# spherical-reasoner

**Mechanism-Isolated Kuramoto & Spherical Fixed-Point Recurrent Constraint Solvers** — dissecting *why* oscillator/hyperspherical recurrent architectures scale test-time compute cleanly on unseen 6×6 Sudoku symmetry orbits (zero solution overlap, 100% unique solutions).

---

## What We Found (Decomposing Oscillator Physics Step-by-Step)

On 6×6 Sudoku puzzles drawn from **strictly disjoint symmetry orbits** (26 train / 11 held-out validation orbits, **0% solution overlap**, **0.0% training-solution lookup compatibility**, **100% unique solutions** verified by exact MRV backtracking), we held every shared architectural component fixed (`~270k` params, `dim=160`, 4 heads, learnable `36×36` `rel_bias`, persistent additive `clue_field`, `local_coup` MLP, learned step size `dt`, and `T_train ~ Uniform{3, 4, 5}`) and changed **one mechanism at a time**:

| Model (`~270k` params, `T_train ~ U{3,4,5}`) | Params | Held-Out Orbits ID (12–16 clues, `T=4 → 8 → 16 → 32`) | **Held-Out Orbits HARD (8–10 clues, `T=4 → 8 → 16 → 32`)** |
|---|---:|---|---|
| **Train-Solution Lookup Baseline** | — | `0.0%` | `0.0%` |
| **1. `loop_softmax`** *(positive softmax + RMSNorm)* | 269,991 | `24.3% → 18.1% → 0.0% → 0.0%` | `0.0% → 1.3% → 0.0% → 0.0%` |
| **2. `loop_signed`** *(signed `tanh` + RMSNorm, NO sphere/$\Omega$)* | 269,991 | `37.6% → 85.3% → 94.8% → 95.0%` | `0.6% → 39.5% → 69.9% → 77.1%` |
| **3. `kuramoto_no_omega`** *(per-oscillator $S^3$ sphere + tangent, $\Omega=0$)* | 269,831 | **`69.1% → 97.6% → 98.9% → 99.4%`** | **`12.6% → 77.5% → 87.9% → 89.5%`** |
| **4. `kuramoto_full`** *(sphere + tangent + skew $\Omega$)* | 270,471 | `66.8% → 97.3% → 98.8% → 99.0%` | `10.1% → 74.0% → 85.6% → 87.5%` |

![Multi-Orbit Kuramoto Mechanism Isolation](results/r3_kuramoto_multiorbit.png)

### Three Clean Takeaways
1. **Signed / frustrated coupling (`loop_softmax → loop_signed`)** drove the largest jump (`0.0% → 77.1%` Hard OOD at `T=32`). Positive softmax attention struggles to express mutual-exclusion constraints and destabilizes when looped (`24.3% → 0.0%`).
2. **Per-oscillator unit-sphere manifold + tangent-plane projection (`loop_signed → kuramoto_no_omega`)** delivered a major independent second boost: **+38.0 pts at `T=8`** (`39.5% → 77.5%` Hard — ~2× faster test-time settling) and **+12.4 pts at `T=32`** (`77.1% → 89.5%` Hard, cutting Hard error >2×; `95.0% → 99.4%` ID, cutting ID error 8×).
3. **Skew natural frequency $\Omega$ (`kuramoto_no_omega → kuramoto_full`)** slightly *hurt* on static constraint satisfaction (`89.5% → 87.5%` Hard) — **overdamped spherical gradient flow ($\Omega = 0$)** outperformed oscillatory precession here.

---

## Experimental Journey (Including Early Confounders Caught in Review)

We keep our earlier confounded runs in `experiments/` and `results/` for full transparency:
- **Round 1 (`exp2_kuramoto.py`)** compared Kuramoto with `36×36` `rel_bias` against Transformer baselines *without* `rel_bias`.
- **Round 2 (`r2_kuramoto_control.py`)** added `rel_bias` to Looped Transformer (`95.0%` vs `0.1%` Hard), **but** an adversarial audit caught two flaws: (a) permuting a single canonical 6×6 template generated a symmetry orbit of only 34,560 boards (so `49.3%` of Hard ground-truth solutions overlapped training and `53.4%` were solvable by training-solution lookup), and (b) multiple mechanisms changed at once.
- **Round 3 (`r3_kuramoto_multiorbit.py`)** fixed both flaws cleanly via exact canonical orbit splitting (26 train / 11 held-out val orbits, `0.0%` lookup baseline, `100%` unique solutions) and the 4-way mechanism ablation above.

---

## Related Work

- **AKOrN — Artificial Kuramoto Oscillatory Neurons** (Miyato, Löwe, Geiger & Welling, ICLR 2025 Oral) introduced spherical Kuramoto oscillatory units for Sudoku test-time compute scaling, adversarial robustness, and object binding.
- **Spherical Fixed-Point Reasoners (SFPRM)** (Zela et al., 2026, arXiv:2610.25646) independently demonstrated that moving looped fixed-point reasoners onto the unit hypersphere (`nGPT`-style geodesic updates) eliminates Euclidean drift and reaches SOTA on Sudoku-Extreme, Maze-Hard, and Mini-ARC — matching our ablation finding that overdamped spherical geometry ($\Omega = 0$) is the core attractor mechanism for static constraint satisfaction.

---

## Usage & Tests

```bash
pip install -e .
python tests/test_spherical_reasoner.py
```
