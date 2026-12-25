"""
Round 2 Control A: Kuramoto 2x2 Fair-Fight Control (rel_bias isolation)
Directly tests the Round 1 confounder on 6x6 Sudoku (ID 14-18 clues + Hard OOD 10-12 clues):
  2x2 Factorial Matrix (all weight-tied, trained at T_train=4, tested T=2,4,8,16,32):
    1. Looped Transformer (no rel_bias)
    2. Looped Transformer (+ learnable 36x36 rel_bias)   <-- key missing control!
    3. Kuramoto Oscillators (no rel_bias)                <-- isolates pure oscillator physics!
    4. Kuramoto Oscillators (+ learnable 36x36 rel_bias)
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


def generate_solved_6x6_batch(n, rng):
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
        b = rng.permutation(6)[base]
        row_idx = []
        for band in rng.permutation(3):
            r = [2 * band, 2 * band + 1]
            if rng.rand() < 0.5:
                r = r[::-1]
            row_idx.extend(r)
        b = b[row_idx, :]
        col_idx = []
        for st in rng.permutation(2):
            col_idx.extend(list(3 * st + rng.permutation(3)))
        boards[i] = b[:, col_idx]
    return boards


def make_sudoku_dataset(n, min_clues, max_clues, seed):
    rng = np.random.RandomState(seed)
    sols = generate_solved_6x6_batch(n, rng)
    puzzles = np.zeros_like(sols)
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
    preds = preds_flat.cpu().numpy().reshape(-1, 6, 6)
    puz = puzzles_flat.cpu().numpy().reshape(-1, 6, 6)
    valid = 0
    for i in range(preds.shape[0]):
        b, p = preds[i], puz[i]
        given = p > 0
        if not np.all(b[given] == (p[given] - 1)):
            continue
        ok = all(len(set(b[r, :])) == 6 for r in range(6)) and all(len(set(b[:, c])) == 6 for c in range(6))
        if ok:
            for br in range(0, 6, 2):
                for bc in range(0, 6, 3):
                    if len(set(b[br:br + 2, bc:bc + 3].ravel())) != 6:
                        ok = False
                        break
        if ok:
            valid += 1
    return valid / preds.shape[0]


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class LoopedSudokuTransformer(nn.Module):
    def __init__(self, dim=160, n_heads=4, use_rel_bias=False):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.use_rel_bias = use_rel_bias

        self.tok_emb = nn.Embedding(7, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, 36, dim) * 0.02)
        self.in_gate = nn.Linear(dim, dim)
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        if use_rel_bias:
            self.rel_bias = nn.Parameter(torch.zeros(n_heads, 36, 36))
        self.norm2 = RMSNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))
        self.norm_out = RMSNorm(dim)
        self.head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 6))

    def forward(self, x, n_steps=4):
        B, T = x.shape
        c = self.tok_emb(x) + self.pos_emb
        h = c
        scale = 1.0 / math.sqrt(self.head_dim)
        for _ in range(n_steps):
            u = self.norm1(h + 0.1 * self.in_gate(c))
            q, k, v = self.qkv(u).chunk(3, dim=-1)
            q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            if self.use_rel_bias:
                scores = scores + self.rel_bias.unsqueeze(0)
            attn = F.softmax(scores, dim=-1)
            out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, -1)
            h = h + self.proj(out)
            h = h + self.ff(self.norm2(h))
        return self.head(self.norm_out(h))


class KuramotoOscillatorNet(nn.Module):
    def __init__(self, dim=160, n_heads=4, osc_dim=4, use_rel_bias=False):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.osc_dim = osc_dim
        self.n_osc = dim // osc_dim
        self.use_rel_bias = use_rel_bias

        self.tok_emb = nn.Embedding(7, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, 36, dim) * 0.02)
        self.clue_field = nn.Linear(dim, dim)
        self.omega_raw = nn.Parameter(torch.randn(self.n_osc, osc_dim, osc_dim) * 0.15)
        if use_rel_bias:
            self.rel_bias = nn.Parameter(torch.zeros(n_heads, 36, 36))
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.local_coup = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))
        self.log_dt = nn.Parameter(torch.tensor(math.log(0.45)))
        self.readout = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 6))

    def _sphere_norm(self, x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def _project_tangent(self, x, v):
        return v - (x * v).sum(dim=-1, keepdim=True) * x

    def forward(self, idx, n_steps=4):
        B, T = idx.shape
        inp = self.tok_emb(idx) + self.pos_emb
        c = self.clue_field(inp).view(B, T, self.n_osc, self.osc_dim)
        x = self._sphere_norm(inp.view(B, T, self.n_osc, self.osc_dim))
        omega = 0.5 * (self.omega_raw - self.omega_raw.transpose(-1, -2))
        dt = self.log_dt.exp().clamp(0.05, 1.0)
        scale = 1.0 / math.sqrt(self.head_dim)

        for _ in range(n_steps):
            xf = x.view(B, T, self.dim)
            q, k, v = self.qkv(xf).chunk(3, dim=-1)
            q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            if self.use_rel_bias:
                scores = scores + self.rel_bias.unsqueeze(0)
            J = torch.tanh(scores) / math.sqrt(T)
            coupled = torch.matmul(J, v).transpose(1, 2).contiguous().view(B, T, self.dim)
            field = (self.out_proj(coupled) + self.local_coup(xf)).view(B, T, self.n_osc, self.osc_dim) + c
            rot = torch.einsum("kij,btkj->btki", omega, x)
            pull = self._project_tangent(x, field)
            x = self._sphere_norm(x + dt * (rot + pull))

        return self.readout(x.view(B, T, self.dim))


def run():
    print("=" * 74)
    print("R2 CONTROL A: Kuramoto vs Looped Transformer — 2x2 rel_bias Isolation")
    print("=" * 74)
    train_puz, train_sol = make_sudoku_dataset(24000, 14, 18, seed=1)
    val_id_puz, val_id_sol = make_sudoku_dataset(1000, 14, 18, seed=2)
    val_hard_puz, val_hard_sol = make_sudoku_dataset(1000, 10, 12, seed=3)

    configs = [
        ("loop_tf_nobias", lambda: LoopedSudokuTransformer(160, 4, use_rel_bias=False)),
        ("loop_tf_bias", lambda: LoopedSudokuTransformer(160, 4, use_rel_bias=True)),
        ("kuramoto_nobias", lambda: KuramotoOscillatorNet(160, 4, 4, use_rel_bias=False)),
        ("kuramoto_bias", lambda: KuramotoOscillatorNet(160, 4, 4, use_rel_bias=True)),
    ]

    results = {}
    n_iters = 1600
    batch_size = 128

    for name, ctor in configs:
        set_seed(SEED)
        model = ctor().to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters)
        t0 = time.time()

        model.train()
        for step in range(1, n_iters + 1):
            ix = torch.randint(0, len(train_puz), (batch_size,))
            px, sy = train_puz[ix].to(DEVICE), train_sol[ix].to(DEVICE)
            t_cur = int(np.random.choice([3, 4, 5]))
            logits = model(px, n_steps=t_cur)
            loss = F.cross_entropy(logits.reshape(-1, 6), sy.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 400 == 0:
                blank = (px == 0)
                acc = (logits.argmax(-1)[blank] == sy[blank]).float().mean().item()
                print(f"  [{name:15s}] step {step:4d}/{n_iters} | loss={loss.item():.4f} | blank_acc={acc*100:5.1f}%")

        model.eval()
        id_board, hard_board = {}, {}
        with torch.no_grad():
            for ts in [2, 4, 8, 16, 32]:
                p_id = torch.cat([model(val_id_puz[i:i+256].to(DEVICE), n_steps=ts).argmax(-1).cpu()
                                  for i in range(0, len(val_id_puz), 256)])
                p_hd = torch.cat([model(val_hard_puz[i:i+256].to(DEVICE), n_steps=ts).argmax(-1).cpu()
                                  for i in range(0, len(val_hard_puz), 256)])
                id_board[str(ts)] = round(verify_sudoku_validity(p_id, val_id_puz) * 100, 2)
                hard_board[str(ts)] = round(verify_sudoku_validity(p_hd, val_hard_puz) * 100, 2)

        elapsed = time.time() - t0
        results[name] = {"params": n_params, "time_s": round(elapsed, 1), "id_board": id_board, "hard_board": hard_board}
        print(f"  => [{name:15s}] params={n_params:,} ({elapsed:.1f}s)")
        print(f"     ID   valid-board%: {id_board}")
        print(f"     HARD valid-board%: {hard_board}")

    with open("r2_kuramoto_control.json", "w") as f:
        json.dump(results, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    ts_list = [2, 4, 8, 16, 32]
    styles = {
        "loop_tf_nobias": ("Looped TF (no rel_bias)", "#9ca3af", "--"),
        "loop_tf_bias": ("Looped TF (+ rel_bias)", "#f59e0b", "-."),
        "kuramoto_nobias": ("Kuramoto (no rel_bias)", "#3b82f6", "-"),
        "kuramoto_bias": ("Kuramoto (+ rel_bias)", "#10b981", "-"),
    }
    for ax, key, title in [
        (axes[0], "id_board", "In-Distribution (14-18 Clues)"),
        (axes[1], "hard_board", "Hard OOD Puzzles (10-12 Clues)"),
    ]:
        for k, (lbl, col, ls) in styles.items():
            ys = [results[k][key][str(t)] for t in ts_list]
            ax.plot(ts_list, ys, marker="o", linewidth=2.3, linestyle=ls, color=col, label=lbl)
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

    fig.suptitle("Round 2 Control A: Kuramoto vs Looped Transformer (2x2 rel_bias Isolation)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig("r2_kuramoto_control.png", bbox_inches="tight")
    print("DONE R2 KURAMOTO CONTROL")


if __name__ == "__main__":
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'})")
    run()
