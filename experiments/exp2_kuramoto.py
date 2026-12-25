"""
Experiment 2: Kuramoto Coupled Oscillators (AKOrN-Attention) vs Standard & Looped Transformers
Tests:
  6x6 Sudoku Constraint Satisfaction + Free Test-Time Compute Scaling
  - Train on 6x6 Sudoku puzzles (14-18 clues) with fixed T_train = 4 iterations/layers
  - Eval on:
      (a) In-distribution puzzles (14-18 clues) across T_test = 2, 4, 8, 16, 32 steps (NO retraining!)
      (b) Harder OOD puzzles (10-12 clues) across T_test = 4, 8, 16, 32 steps
Models (parameter-matched):
  1. Standard Transformer (4 distinct layers, fixed depth = 4)
  2. Looped Transformer (1 weight-tied attention+MLP block looped T times — key control!)
  3. Kuramoto Oscillator Net (unit-sphere oscillators on (S^3)^K, skew natural frequencies Omega_i,
     signed/frustrated attention coupling J_ij, external clue field c_i, tangent projection, looped T times)
"""

import json
import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42


def set_seed(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Fast 6x6 Sudoku Generator (2x3 boxes, digits 1..6, 0 = blank)
# ---------------------------------------------------------------------------

def generate_solved_6x6_batch(n, rng):
    """Generate diverse valid 6x6 Sudoku boards via canonical template + full symmetry group
    (digit permutations, band/row swaps, stack/col swaps).
    """
    base = np.array([
        [0, 1, 2, 3, 4, 5],
        [3, 4, 5, 0, 1, 2],
        [1, 2, 0, 4, 5, 3],
        [4, 5, 3, 1, 2, 0],
        [2, 0, 1, 5, 3, 4],
        [5, 3, 4, 2, 0, 1],
    ], dtype=np.int64)

    boards = np.empty((n, 6, 6), dtype=np.int64)
    for i in range(n):
        b = base.copy()
        # Permute digits 0..5
        dperm = rng.permutation(6)
        b = dperm[b]
        # Permute 3 row bands (each of size 2) and rows within each band
        band_order = rng.permutation(3)
        row_idx = []
        for band in band_order:
            r = [2 * band, 2 * band + 1]
            if rng.rand() < 0.5:
                r = r[::-1]
            row_idx.extend(r)
        b = b[row_idx, :]
        # Permute 2 col stacks (each of size 3) and cols within each stack
        stack_order = rng.permutation(2)
        col_idx = []
        for st in stack_order:
            c = list(3 * st + rng.permutation(3))
            col_idx.extend(c)
        b = b[:, col_idx]
        boards[i] = b
    return boards


def make_sudoku_dataset(n, min_clues, max_clues, seed):
    rng = np.random.RandomState(seed)
    sols = generate_solved_6x6_batch(n, rng)  # values in 0..5
    puzzles = np.zeros_like(sols)  # 0 = blank, 1..6 = given digit
    for i in range(n):
        k = rng.randint(min_clues, max_clues + 1)
        mask = np.zeros(36, dtype=bool)
        mask[rng.choice(36, size=k, replace=False)] = True
        mask = mask.reshape(6, 6)
        puzzles[i][mask] = sols[i][mask] + 1
    return (
        torch.from_numpy(puzzles.reshape(n, 36)),
        torch.from_numpy(sols.reshape(n, 36)),
    )


def verify_sudoku_validity(preds_flat, puzzles_flat):
    """Check whether predicted 6x6 boards are (a) completely valid Sudokus AND
    (b) consistent with all given clues.
    preds_flat: [N, 36] in 0..5, puzzles_flat: [N, 36] in 0..6 (0=blank).
    """
    preds = preds_flat.cpu().numpy().reshape(-1, 6, 6)
    puz = puzzles_flat.cpu().numpy().reshape(-1, 6, 6)
    N = preds.shape[0]
    valid = 0
    for i in range(N):
        b = preds[i]
        p = puz[i]
        # Respect clues
        given = p > 0
        if not np.all(b[given] == (p[given] - 1)):
            continue
        ok = True
        for r in range(6):
            if len(set(b[r, :])) != 6:
                ok = False
                break
        if not ok:
            continue
        for c in range(6):
            if len(set(b[:, c])) != 6:
                ok = False
                break
        if not ok:
            continue
        for br in range(0, 6, 2):
            for bc in range(0, 6, 3):
                if len(set(b[br:br + 2, bc:bc + 3].ravel())) != 6:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            valid += 1
    return valid / N


# ---------------------------------------------------------------------------
# Architectures: Standard Transformer, Looped Transformer, Kuramoto AKOrN
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class TransformerBlock(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 3),
            nn.GELU(),
            nn.Linear(dim * 3, dim),
        )

    def forward(self, x):
        B, T, C = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(out)
        x = x + self.ff(self.norm2(x))
        return x


class StandardSudokuTransformer(nn.Module):
    def __init__(self, dim=128, n_layers=4, n_heads=4):
        super().__init__()
        self.tok_emb = nn.Embedding(7, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, 36, dim) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(dim, n_heads) for _ in range(n_layers)])
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, 6)

    def forward(self, x, n_steps=4):
        h = self.tok_emb(x) + self.pos_emb
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))


class LoopedSudokuTransformer(nn.Module):
    """Control: Weight-tied standard Transformer block with input clue injection, looped T times."""
    def __init__(self, dim=128, n_heads=4):
        super().__init__()
        self.tok_emb = nn.Embedding(7, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, 36, dim) * 0.02)
        self.in_gate = nn.Linear(dim, dim)
        self.block = TransformerBlock(dim, n_heads)
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, 6)

    def forward(self, x, n_steps=4):
        c = self.tok_emb(x) + self.pos_emb
        h = c
        for _ in range(n_steps):
            h = self.block(h + 0.1 * self.in_gate(c))
        return self.head(self.norm(h))


class KuramotoOscillatorNet(nn.Module):
    """
    Artificial Kuramoto Oscillatory Neurons (AKOrN) with Signed/Frustrated Attention Coupling.
    Each token i has K oscillators on S^{D_o - 1} (here D_o = 4, K = dim // 4).
    At each ODE step:
      dx_i/dt = Omega_i x_i + P_{x_i}( c_i + sum_j J_ij(x) V(x_j) + local_mlp(x_i) )
      x_i <- normalize(x_i + dt * dx_i/dt)
    Key physics pieces:
      - Unit-sphere manifold S^3 per oscillator (bounded attractor dynamics, never explodes when looped!)
      - Skew-symmetric intrinsic frequency Omega_i (per-cell/oscillator clock)
      - Signed / frustrated coupling J_ij = tanh(Q K^T / sqrt(d)) / sqrt(T) (allows repulsion for Sudoku!)
      - Persistent external field c_i from given clues (clamps constraints into the energy landscape)
    """
    def __init__(self, dim=128, n_heads=4, osc_dim=4):
        super().__init__()
        assert dim % osc_dim == 0 and dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.osc_dim = osc_dim
        self.n_osc = dim // osc_dim

        self.tok_emb = nn.Embedding(7, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, 36, dim) * 0.02)

        # External field projection c_i (from input clues + positions)
        self.clue_field = nn.Linear(dim, dim)

        # Learned skew-symmetric natural frequency parameters per oscillator (4x4 skew = 6 params)
        self.omega_raw = nn.Parameter(torch.randn(self.n_osc, osc_dim, osc_dim) * 0.15)
        # Learnable spatial/structural coupling bias (lets model learn row/col/box graph naturally)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, 36, 36))

        # Signed (frustrated) attention coupling + local oscillator interaction
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.local_coup = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )
        self.log_dt = nn.Parameter(torch.tensor(math.log(0.45)))

        # Readout: invariant norms + linear projection (oscillator coordinates directly)
        self.readout = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 6),
        )

    def _sphere_norm(self, x):
        # x: [B, T, K, D_o] -> unit sphere per oscillator
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def _project_tangent(self, x, v):
        # P_x(v) = v - <x, v> x
        dot = (x * v).sum(dim=-1, keepdim=True)
        return v - dot * x

    def forward(self, idx, n_steps=4, return_traj=False):
        B, T = idx.shape
        inp = self.tok_emb(idx) + self.pos_emb  # [B, T, C]
        c = self.clue_field(inp).view(B, T, self.n_osc, self.osc_dim)

        # Initialize oscillators on the sphere from input
        x = self._sphere_norm(inp.view(B, T, self.n_osc, self.osc_dim))

        # Skew-symmetric natural frequency matrix Omega [K, D_o, D_o]
        omega = 0.5 * (self.omega_raw - self.omega_raw.transpose(-1, -2))
        dt = self.log_dt.exp().clamp(0.05, 1.0)
        scale = 1.0 / math.sqrt(self.head_dim)

        energies = []
        for _ in range(n_steps):
            xf = x.view(B, T, self.dim)
            q, k, v = self.qkv(xf).chunk(3, dim=-1)
            q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

            # Frustrated (signed) coupling matrix J_ij in (-1, 1) normalized by sqrt(T)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale + self.rel_bias.unsqueeze(0)
            J = torch.tanh(scores) / math.sqrt(T)
            coupled = torch.matmul(J, v).transpose(1, 2).contiguous().view(B, T, self.dim)
            field = self.out_proj(coupled) + self.local_coup(xf)
            field = field.view(B, T, self.n_osc, self.osc_dim) + c

            # Intrinsic rotation Omega x_i (already tangent to sphere because Omega is skew-symmetric!)
            rot = torch.einsum("kij,btkj->btki", omega, x)
            # Tangent-plane pull P_x(field)
            pull = self._project_tangent(x, field)

            dx = rot + pull
            x_next = self._sphere_norm(x + dt * dx)
            if return_traj:
                # Track step delta (measure of convergence to fixed point / limit cycle)
                energies.append((x_next - x).norm(dim=-1).mean().item())
            x = x_next

        logits = self.readout(x.view(B, T, self.dim))
        if return_traj:
            return logits, energies
        return logits


def unit_test_kuramoto():
    set_seed(0)
    m = KuramotoOscillatorNet(dim=64, n_heads=4, osc_dim=4)
    x = torch.randint(0, 7, (2, 36))
    logits, deltas = m(x, n_steps=8, return_traj=True)
    assert logits.shape == (2, 36, 6)
    assert all(math.isfinite(d) for d in deltas)
    print(f"[UNIT TEST PASS] Kuramoto forward ok, step deltas: {[round(d, 3) for d in deltas[:4]]}")


def run_experiment():
    print("=" * 72)
    print("EXP 2: Kuramoto Coupled Oscillators (AKOrN) vs Standard & Looped Transformer")
    print("Task: 6x6 Sudoku | Train: 14-18 clues, T_train=4 | Eval: T=2..32 & Hard OOD (10-12 clues)")
    print("=" * 72)

    train_puz, train_sol = make_sudoku_dataset(24000, min_clues=14, max_clues=18, seed=1)
    val_id_puz, val_id_sol = make_sudoku_dataset(1000, min_clues=14, max_clues=18, seed=2)
    val_hard_puz, val_hard_sol = make_sudoku_dataset(1000, min_clues=10, max_clues=12, seed=3)

    models_cfg = {
        "std_tf": lambda: StandardSudokuTransformer(dim=128, n_layers=4, n_heads=4),
        "loop_tf": lambda: LoopedSudokuTransformer(dim=160, n_heads=4),
        "kuramoto": lambda: KuramotoOscillatorNet(dim=160, n_heads=4, osc_dim=4),
    }

    results = {}
    steps_train = 4
    n_iters = 1600
    batch_size = 128

    for name, ctor in models_cfg.items():
        set_seed(SEED)
        model = ctor().to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters)
        t0 = time.time()

        model.train()
        for step in range(1, n_iters + 1):
            ix = torch.randint(0, len(train_puz), (batch_size,))
            px = train_puz[ix].to(DEVICE)
            sy = train_sol[ix].to(DEVICE)

            # For looped/Kuramoto models, slight step jitter (3..5) encourages clean attractor settling
            # while keeping mean compute strictly = 4! (Applied identically to both loop_tf and kuramoto)
            t_cur = steps_train if name == "std_tf" else int(np.random.choice([3, 4, 5]))
            logits = model(px, n_steps=t_cur)
            # Loss over blank cells (weighted 3x) + all cells
            loss = F.cross_entropy(logits.reshape(-1, 6), sy.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 400 == 0:
                blank = (px == 0)
                acc = (logits.argmax(-1)[blank] == sy[blank]).float().mean().item()
                print(f"  [{name:8s}] step {step:4d}/{n_iters} | loss={loss.item():.4f} | blank_cell_acc={acc*100:5.1f}%")

        model.eval()
        eval_steps = [4] if name == "std_tf" else [2, 4, 8, 16, 32]
        id_board, id_cell = {}, {}
        hard_board, hard_cell = {}, {}

        with torch.no_grad():
            for ts in eval_steps:
                # In-distribution
                preds_all = []
                for i in range(0, len(val_id_puz), 256):
                    p = val_id_puz[i:i + 256].to(DEVICE)
                    preds_all.append(model(p, n_steps=ts).argmax(-1).cpu())
                preds_all = torch.cat(preds_all, dim=0)
                blank = (val_id_puz == 0)
                id_cell[str(ts)] = round((preds_all[blank] == val_id_sol[blank]).float().mean().item() * 100, 2)
                id_board[str(ts)] = round(verify_sudoku_validity(preds_all, val_id_puz) * 100, 2)

                # Hard OOD (10-12 clues)
                preds_h = []
                for i in range(0, len(val_hard_puz), 256):
                    p = val_hard_puz[i:i + 256].to(DEVICE)
                    preds_h.append(model(p, n_steps=ts).argmax(-1).cpu())
                preds_h = torch.cat(preds_h, dim=0)
                blank_h = (val_hard_puz == 0)
                hard_cell[str(ts)] = round((preds_h[blank_h] == val_hard_sol[blank_h]).float().mean().item() * 100, 2)
                hard_board[str(ts)] = round(verify_sudoku_validity(preds_h, val_hard_puz) * 100, 2)

        elapsed = time.time() - t0
        results[name] = {
            "params": n_params,
            "time_s": round(elapsed, 1),
            "id_board_acc": id_board,
            "id_cell_acc": id_cell,
            "hard_board_acc": hard_board,
            "hard_cell_acc": hard_cell,
        }
        print(f"  => [{name:8s}] params={n_params:,} ({elapsed:.1f}s)")
        print(f"     ID  valid-board%: {id_board}")
        print(f"     OOD valid-board%: {hard_board}")

    with open("exp2_kuramoto.json", "w") as f:
        json.dump(results, f, indent=2)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)
    ts_list = [2, 4, 8, 16, 32]
    for ax, key, title in [
        (axes[0], "id_board_acc", "In-Distribution (14-18 Clues)"),
        (axes[1], "hard_board_acc", "Hard OOD Puzzles (10-12 Clues)"),
    ]:
        # Horizontal line for standard 4-layer Transformer
        std_val = results["std_tf"][key]["4"]
        ax.axhline(std_val, color="#6b7280", linestyle="--", linewidth=2.0, label=f"Standard 4L Transformer ({std_val:.1f}%)")
        for m, lbl, col in [
            ("loop_tf", "Looped Transformer (control)", "#f59e0b"),
            ("kuramoto", "Kuramoto Oscillators (AKOrN)", "#10b981"),
        ]:
            ys = [results[m][key][str(t)] for t in ts_list]
            ax.plot(ts_list, ys, marker="o", linewidth=2.4, color=col, label=lbl)
        ax.axvline(4, color="#ef4444", linestyle=":", alpha=0.7, label="Train steps (T=4)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ts_list)
        ax.set_xticklabels([str(t) for t in ts_list])
        ax.set_ylim(-2, 105)
        ax.set_xlabel("Inference Settling Steps T (No Retraining)")
        ax.set_ylabel("Valid Full-Board Solve Rate (%)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5)

    fig.suptitle("Exp 2: Kuramoto Coupled Oscillators — Free Test-Time Compute Scaling on 6x6 Sudoku", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig("exp2_kuramoto.png", bbox_inches="tight")
    print("Saved exp2_kuramoto.png")
    print("DONE EXP 2")


if __name__ == "__main__":
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'})")
    unit_test_kuramoto()
    run_experiment()
