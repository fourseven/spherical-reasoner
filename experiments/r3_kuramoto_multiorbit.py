"""
Multi-Orbit, Unique-Solution, Mechanism-Isolated Kuramoto Control (6x6 Sudoku)
Directly addresses every peer-review finding (B5, B6, I9) on our earlier Kuramoto run:

  1. ZERO SYMMETRY-ORBIT OVERLAP (Fixes B5):
     - Discovers diverse 6x6 Sudoku symmetry orbits via randomized backtracking + exact
       canonical min-lex form across all 3,456 spatial symmetries (3! band * 2^3 row * 2! stack * 3!^2 col)
       and canonical digit relabeling.
     - Strictly partitions orbits into DISJOINT Train Orbits (~70%) and Held-Out Val Orbits (~30%).
     - Generates 100% UNIQUE-SOLUTION validation puzzles (verified via exact backtracking solver:
       #completions == 1!) for both In-Distribution (12-15 clues) and Hard Clue-Density OOD (9-11 clues).
     - Audits & prints: orbit overlap (must be 0), exact solution overlap (must be 0),
       training-solution lookup baseline compatibility rate, and uniqueness rate (must be 100%).

  2. MECHANISM ISOLATION (Fixes B6):
     All 4 models share IDENTICAL dim=160, 4 heads, learnable 36x36 rel_bias, identical persistent
     additive clue field, identical learned step size dt, and identical T_train ~ Uniform{3, 4, 5}:
       1. loop_softmax      : Positive softmax attention + residual RMSNorm (standard looped Transformer)
       2. loop_signed       : Signed tanh(scores)/sqrt(T) coupling + persistent clue field + learned dt
                              (NO unit-sphere norm, NO tangent projection, NO skew rotation Omega!)
       3. kuramoto_no_omega : Unit-sphere (S^3)^K + tangent projection + signed coupling + clue field, Omega=0
       4. kuramoto_full     : Full AKOrN Kuramoto (unit-sphere + tangent projection + skew Omega + signed coupling)

  3. FULL METRICS (Fixes I9):
     Reports exact ground-truth board recovery %, valid-Sudoku board %, blank-cell accuracy %,
     and clue-preservation % across inference steps T = 2, 4, 8, 16, 32 (zero retraining).
"""

import json
import math
import time
from itertools import permutations, product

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
# Fast 6x6 Sudoku Backtracking Solver, Uniqueness Checker & Exact Orbit Canonicalizer
# ---------------------------------------------------------------------------

def solve_random_6x6(rng):
    """Generate a uniformly-diverse valid 6x6 Sudoku board from scratch via randomized backtracking."""
    board = np.full((6, 6), -1, dtype=np.int64)
    row_used = [0] * 6
    col_used = [0] * 6
    box_used = [0] * 6

    def backtrack(idx):
        if idx == 36:
            return True
        r, c = divmod(idx, 6)
        b = (r // 2) * 2 + (c // 3)
        used = row_used[r] | col_used[c] | box_used[b]
        cands = [d for d in range(6) if not (used & (1 << d))]
        if not cands:
            return False
        rng.shuffle(cands)
        for d in cands:
            bit = 1 << d
            board[r, c] = d
            row_used[r] |= bit
            col_used[c] |= bit
            box_used[b] |= bit
            if backtrack(idx + 1):
                return True
            row_used[r] ^= bit
            col_used[c] ^= bit
            box_used[b] ^= bit
        board[r, c] = -1
        return False

    assert backtrack(0)
    return board


def count_solutions_6x6(puzzle_flat, limit=2):
    """Exact MRV backtracking solver: returns number of valid completions capped at `limit`.
    puzzle_flat: length-36 array with 0=blank, 1..6=given digit.
    """
    board = [x - 1 for x in puzzle_flat]  # -1=blank, 0..5=digit
    row_used = [0] * 6
    col_used = [0] * 6
    box_used = [0] * 6
    blanks = []
    for idx, val in enumerate(board):
        r, c = divmod(idx, 6)
        b = (r // 2) * 2 + (c // 3)
        if val >= 0:
            bit = 1 << val
            if (row_used[r] | col_used[c] | box_used[b]) & bit:
                return 0
            row_used[r] |= bit
            col_used[c] |= bit
            box_used[b] |= bit
        else:
            blanks.append((idx, r, c, b))

    count = 0

    def dfs(remaining):
        nonlocal count
        if not remaining:
            count += 1
            return
        # MRV: pick blank with fewest legal digits
        best_i = -1
        best_mask = 0
        best_cnt = 10
        for i, (idx, r, c, b) in enumerate(remaining):
            avail = 0x3F & ~(row_used[r] | col_used[c] | box_used[b])
            c_bits = avail.bit_count()
            if c_bits == 0:
                return
            if c_bits < best_cnt:
                best_cnt = c_bits
                best_i = i
                best_mask = avail
                if c_bits == 1:
                    break
        idx, r, c, b = remaining[best_i]
        nxt_rem = remaining[:best_i] + remaining[best_i + 1:]
        m = best_mask
        while m:
            bit = m & -m
            m ^= bit
            row_used[r] |= bit
            col_used[c] |= bit
            box_used[b] |= bit
            dfs(nxt_rem)
            row_used[r] ^= bit
            col_used[c] ^= bit
            box_used[b] ^= bit
            if count >= limit:
                return

    dfs(blanks)
    return count


def build_spatial_symmetry_tables():
    """Precompute all 48 row-perms x 72 col-perms = 3,456 spatial symmetries of 6x6 (2x3 box) Sudoku."""
    row_perms = []
    for bands in permutations(range(3)):
        for flips in product([0, 1], repeat=3):
            rp = []
            for band, fl in zip(bands, flips):
                rp.extend([2 * band + fl, 2 * band + (1 - fl)])
            row_perms.append(rp)
    col_perms = []
    for stacks in permutations(range(2)):
        for p0 in permutations(range(3)):
            for p1 in permutations(range(3)):
                cp = [3 * stacks[0] + x for x in p0] + [3 * stacks[1] + x for x in p1]
                col_perms.append(cp)
    return np.array(row_perms, dtype=np.int64), np.array(col_perms, dtype=np.int64)


ROW_PERMS, COL_PERMS = build_spatial_symmetry_tables()


def canonical_orbit_id(board):
    """Exact canonical representative of a 6x6 board under full symmetry group (spatial + digit relabeling).
    Fast vectorized inner loop over 72 col-perms per 48 row-perms -> ~8ms per board!
    """
    best = None
    # Note: after permuting rows & cols, the lexicographically smallest digit relabeling
    # assigns 0 to first distinct digit seen in row-major order, 1 to second, etc.
    # Row 0 always becomes [0,1,2,3,4,5], so we just relabel the whole board using row 0's inverse map!
    for rp in ROW_PERMS:
        br = board[rp, :]  # [6, 6]
        # Vectorize over all 72 col permutations: [72, 6, 6]
        brc = br[:, COL_PERMS].transpose(1, 0, 2)  # [72, 6, 6]
        # Row 0 of each is a permutation of 0..5 -> inverse maps digit -> position in row 0!
        inv = np.empty((72, 6), dtype=np.int64)
        inv[np.arange(72)[:, None], brc[:, 0, :]] = np.arange(6)[None, :]
        relabeled = inv[np.arange(72)[:, None, None], brc].reshape(72, 36)
        # Lexicographic minimum over the 72 candidates (compare rows 1..5 = cols 6..35)
        # Fast Python tuple min on just 72 tuples of length 30
        cand = min(map(tuple, relabeled[:, 6:].tolist()))
        if best is None or cand < best:
            best = cand
    return best


def random_symmetry_transform(board, rng):
    """Apply a uniformly random element of the 6x6 Sudoku symmetry group (spatial + digit perm)."""
    b = rng.permutation(6)[board]
    rp = ROW_PERMS[rng.randint(len(ROW_PERMS))]
    cp = COL_PERMS[rng.randint(len(COL_PERMS))]
    return b[rp][:, cp]


def discover_disjoint_orbits(n_samples=300, seed=123):
    """Discover diverse symmetry orbits and split them strictly 70% train / 30% held-out val."""
    rng = np.random.RandomState(seed)
    orbits = {}
    for _ in range(n_samples):
        b = solve_random_6x6(rng)
        cid = canonical_orbit_id(b)
        if cid not in orbits:
            orbits[cid] = b
    orbit_keys = sorted(orbits.keys())
    rng_split = np.random.RandomState(456)
    rng_split.shuffle(orbit_keys)
    n_val = max(6, int(round(0.30 * len(orbit_keys))))
    val_keys = set(orbit_keys[:n_val])
    train_keys = set(orbit_keys[n_val:])
    assert train_keys.isdisjoint(val_keys)
    train_reps = [orbits[k] for k in sorted(train_keys)]
    val_reps = [orbits[k] for k in sorted(val_keys)]
    print(f"[ORBITS] Discovered {len(orbit_keys)} distinct 6x6 symmetry orbits -> {len(train_reps)} train / {len(val_reps)} held-out val (0 overlap!)")
    return train_reps, val_reps, train_keys, val_keys


def make_unique_puzzle(sol_board, target_clues, rng):
    """Carve clues from sol_board down to target_clues while guaranteeing a UNIQUE valid completion."""
    puz = (sol_board.ravel() + 1).copy()
    order = rng.permutation(36)
    clues = 36
    for idx in order:
        if clues <= target_clues:
            break
        saved = puz[idx]
        puz[idx] = 0
        if count_solutions_6x6(puz, limit=2) == 1:
            clues -= 1
        else:
            puz[idx] = saved
    return puz, clues


def make_multiorbit_datasets():
    t0 = time.time()
    train_reps, val_reps, train_keys, val_keys = discover_disjoint_orbits(n_samples=260, seed=123)

    # Training set: 24,000 puzzles from TRAIN ORBITS ONLY (12-16 clues)
    # Note: for training speed, we carve unique puzzles on a 10% subset and random-mask the rest?
    # Better yet: carving unique 6x6 puzzles takes ~0.3ms each -> 24,000 takes ~7s, OR 12,000 takes ~3.5s!
    # Wait: let's make ALL 20,000 train + 1,000 ID val + 1,000 Hard val 100% UNIQUE-SOLUTION puzzles!
    def build_split(reps, n, min_c, max_c, seed, strict_range=True):
        rng = np.random.RandomState(seed)
        puzzles = np.zeros((n, 36), dtype=np.int64)
        sols = np.zeros((n, 36), dtype=np.int64)
        clue_counts = []
        i = 0
        attempts = 0
        while i < n:
            attempts += 1
            rep = reps[rng.randint(len(reps))]
            sol = random_symmetry_transform(rep, rng)
            target = rng.randint(min_c, max_c + 1)
            puz, actual_c = make_unique_puzzle(sol, target, rng)
            if strict_range and not (min_c <= actual_c <= max_c):
                if attempts < n * 20:
                    continue
            puzzles[i] = puz
            sols[i] = sol.ravel()
            clue_counts.append(actual_c)
            i += 1
        return torch.from_numpy(puzzles), torch.from_numpy(sols), clue_counts

    train_puz, train_sol, tr_c = build_split(train_reps, 16000, 12, 16, seed=10, strict_range=False)
    val_id_puz, val_id_sol, id_c = build_split(val_reps, 800, 12, 16, seed=20, strict_range=True)
    val_hard_puz, val_hard_sol, hd_c = build_split(val_reps, 800, 8, 10, seed=30, strict_range=True)

    # Rigorous anti-leakage & lookup-baseline audit (the exact audit Astra ran!)
    train_sol_np = train_sol.numpy()
    train_sol_set = set(map(tuple, train_sol_np.tolist()))

    def audit_val(name, puz_t, sol_t):
        puz_np = puz_t.numpy()
        sol_np = sol_t.numpy()
        exact_sol_overlap = sum(tuple(s) in train_sol_set for s in sol_np.tolist())
        # Verify uniqueness on 100% of val puzzles
        unique_cnt = sum(count_solutions_6x6(p, limit=2) == 1 for p in puz_np)
        # Verify zero orbit overlap on a sample of 100 val boards
        orbit_leak = sum(canonical_orbit_id(s.reshape(6, 6)) in train_keys for s in sol_np[:100])
        # Vectorized lookup baseline: does ANY training solution satisfy all given clues of puzzle p?
        # Check against all unique training solutions
        uniq_tr = np.unique(train_sol_np, axis=0)  # [U, 36]
        lookup_hits = 0
        for p in puz_np:
            given = p > 0
            if np.any(np.all(uniq_tr[:, given] == (p[given] - 1), axis=1)):
                lookup_hits += 1
        stats = {
            "n": len(puz_np),
            "unique_pct": round(unique_cnt / len(puz_np) * 100, 2),
            "orbit_overlap_sample100": orbit_leak,
            "exact_sol_overlap": exact_sol_overlap,
            "train_lookup_baseline_pct": round(lookup_hits / len(puz_np) * 100, 2),
        }
        print(f"  [AUDIT {name:4s}] {stats}")
        assert exact_sol_overlap == 0, f"Solution overlap detected in {name}!"
        assert orbit_leak == 0, f"Orbit overlap detected in {name}!"
        assert unique_cnt == len(puz_np), f"Non-unique puzzle in {name}!"
        return stats

    print(f"[DATA] Built 100% unique-solution multi-orbit datasets in {time.time() - t0:.1f}s")
    print(f"  Clue counts: train={min(tr_c)}..{max(tr_c)} (mean {np.mean(tr_c):.1f}), "
          f"ID={min(id_c)}..{max(id_c)} (mean {np.mean(id_c):.1f}), "
          f"HARD={min(hd_c)}..{max(hd_c)} (mean {np.mean(hd_c):.1f})")
    audit_id = audit_val("ID", val_id_puz, val_id_sol)
    audit_hard = audit_val("HARD", val_hard_puz, val_hard_sol)

    audit = {
        "n_train_orbits": len(train_reps),
        "n_val_orbits": len(val_reps),
        "train_n": len(train_puz),
        "id": audit_id,
        "hard": audit_hard,
    }
    return (train_puz, train_sol), (val_id_puz, val_id_sol), (val_hard_puz, val_hard_sol), audit


def eval_predictions(preds_flat, puzzles_flat, sols_flat):
    preds = preds_flat.cpu().numpy()
    puz = puzzles_flat.cpu().numpy()
    sols = sols_flat.cpu().numpy()
    N = preds.shape[0]

    exact_boards = np.all(preds == sols, axis=1).mean() * 100.0
    blank_mask = (puz == 0)
    blank_acc = (preds[blank_mask] == sols[blank_mask]).mean() * 100.0
    given_mask = (puz > 0)
    clue_pres = (preds[given_mask] == (puz[given_mask] - 1)).mean() * 100.0

    # Valid Sudoku check (for unique-solution puzzles, valid + clue-consistent == exact!)
    valid = 0
    for i in range(N):
        b = preds[i].reshape(6, 6)
        p = puz[i].reshape(6, 6)
        g = p > 0
        if not np.all(b[g] == (p[g] - 1)):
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

    return {
        "exact_board": round(float(exact_boards), 2),
        "valid_board": round(valid / N * 100.0, 2),
        "blank_acc": round(float(blank_acc), 2),
        "clue_pres": round(float(clue_pres), 2),
    }


# ---------------------------------------------------------------------------
# Mechanism-Isolated 4-Way Architecture Suite (Identical rel_bias, clue_field, dt!)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class UnifiedRecurrentSolver(nn.Module):
    """
    Holds EVERY shared piece strictly identical across all 4 variants:
      - dim=160, n_heads=4, learnable 36x36 rel_bias
      - identical persistent additive clue_field(inp)
      - identical qkv, out_proj, local_coup MLP, learned dt, and readout MLP!
    Variants isolate ONE mechanism at a time:
      1. 'loop_softmax'     : Positive softmax coupling + RMSNorm residual stream
      2. 'loop_signed'      : Signed tanh(scores)/sqrt(T) coupling + RMSNorm residual stream (NO sphere, NO Omega!)
      3. 'kuramoto_no_omega': Unit-sphere (S^3)^K + tangent projection + signed coupling (Omega = 0)
      4. 'kuramoto_full'    : Unit-sphere (S^3)^K + tangent projection + skew Omega + signed coupling
    """
    def __init__(self, mode="kuramoto_full", dim=160, n_heads=4, osc_dim=4):
        super().__init__()
        assert mode in ("loop_softmax", "loop_signed", "kuramoto_no_omega", "kuramoto_full")
        self.mode = mode
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.osc_dim = osc_dim
        self.n_osc = dim // osc_dim

        self.tok_emb = nn.Embedding(7, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, 36, dim) * 0.02)
        self.clue_field = nn.Linear(dim, dim)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, 36, 36))

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.local_coup = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))
        self.log_dt = nn.Parameter(torch.tensor(math.log(0.45)))

        if mode in ("loop_softmax", "loop_signed"):
            self.state_norm = RMSNorm(dim)
        if mode == "kuramoto_full":
            self.omega_raw = nn.Parameter(torch.randn(self.n_osc, osc_dim, osc_dim) * 0.15)

        self.readout = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 6))

    def _sphere_norm(self, x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def _project_tangent(self, x, v):
        return v - (x * v).sum(dim=-1, keepdim=True) * x

    def forward(self, idx, n_steps=4):
        B, T = idx.shape
        inp = self.tok_emb(idx) + self.pos_emb
        c = self.clue_field(inp)
        dt = self.log_dt.exp().clamp(0.05, 1.0)
        scale = 1.0 / math.sqrt(self.head_dim)

        if self.mode in ("kuramoto_no_omega", "kuramoto_full"):
            x = self._sphere_norm(inp.view(B, T, self.n_osc, self.osc_dim))
            c_osc = c.view(B, T, self.n_osc, self.osc_dim)
            omega = (
                0.5 * (self.omega_raw - self.omega_raw.transpose(-1, -2))
                if self.mode == "kuramoto_full"
                else None
            )
            for _ in range(n_steps):
                xf = x.view(B, T, self.dim)
                q, k, v = self.qkv(xf).chunk(3, dim=-1)
                q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                scores = torch.matmul(q, k.transpose(-2, -1)) * scale + self.rel_bias.unsqueeze(0)
                J = torch.tanh(scores) / math.sqrt(T)
                coupled = torch.matmul(J, v).transpose(1, 2).contiguous().view(B, T, self.dim)
                field = (self.out_proj(coupled) + self.local_coup(xf)).view(B, T, self.n_osc, self.osc_dim) + c_osc
                pull = self._project_tangent(x, field)
                if omega is not None:
                    dx = torch.einsum("kij,btkj->btki", omega, x) + pull
                else:
                    dx = pull
                x = self._sphere_norm(x + dt * dx)
            return self.readout(x.view(B, T, self.dim))
        else:
            # Euclidean RMSNorm recurrent solver with IDENTICAL clue_field, rel_bias, local_coup, learned dt
            h = self.state_norm(inp)
            for _ in range(n_steps):
                u = self.state_norm(h)
                q, k, v = self.qkv(u).chunk(3, dim=-1)
                q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                scores = torch.matmul(q, k.transpose(-2, -1)) * scale + self.rel_bias.unsqueeze(0)
                if self.mode == "loop_softmax":
                    J = F.softmax(scores, dim=-1)
                else:
                    J = torch.tanh(scores) / math.sqrt(T)
                coupled = torch.matmul(J, v).transpose(1, 2).contiguous().view(B, T, self.dim)
                field = self.out_proj(coupled) + self.local_coup(u) + c
                h = self.state_norm(h + dt * field)
            return self.readout(h)


def run():
    print("=" * 78)
    print("R3 KURAMOTO: Disjoint Multi-Orbit, 100% Unique-Solution 6x6 Sudoku + Mechanism Isolation")
    print("Training steps: T_train ~ Uniform{3, 4, 5} (mean 4) | Eval: T = 2, 4, 8, 16, 32")
    print("=" * 78)

    (train_puz, train_sol), (val_id_puz, val_id_sol), (val_hard_puz, val_hard_sol), audit = make_multiorbit_datasets()

    modes = ["loop_softmax", "loop_signed", "kuramoto_no_omega", "kuramoto_full"]
    results = {"audit": audit, "models": {}}

    n_iters = 2200
    batch_size = 128

    for mode in modes:
        set_seed(SEED)
        model = UnifiedRecurrentSolver(mode=mode, dim=160, n_heads=4, osc_dim=4).to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters)
        data_rng = np.random.RandomState(SEED)  # Independent fixed data sampling RNG across all 4 models!
        t0 = time.time()

        model.train()
        for step in range(1, n_iters + 1):
            ix = data_rng.randint(0, len(train_puz), size=batch_size)
            px = train_puz[ix].to(DEVICE)
            sy = train_sol[ix].to(DEVICE)
            t_cur = int(data_rng.choice([3, 4, 5]))
            logits = model(px, n_steps=t_cur)
            loss = F.cross_entropy(logits.reshape(-1, 6), sy.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 550 == 0:
                blank = (px == 0)
                acc = (logits.argmax(-1)[blank] == sy[blank]).float().mean().item()
                print(f"  [{mode:17s}] step {step:4d}/{n_iters} | loss={loss.item():.4f} | blank_acc={acc*100:5.1f}%")

        model.eval()
        id_metrics, hard_metrics = {}, {}
        with torch.no_grad():
            for ts in [2, 4, 8, 16, 32]:
                p_id = torch.cat([model(val_id_puz[i:i + 256].to(DEVICE), n_steps=ts).argmax(-1).cpu()
                                  for i in range(0, len(val_id_puz), 256)])
                p_hd = torch.cat([model(val_hard_puz[i:i + 256].to(DEVICE), n_steps=ts).argmax(-1).cpu()
                                  for i in range(0, len(val_hard_puz), 256)])
                id_metrics[str(ts)] = eval_predictions(p_id, val_id_puz, val_id_sol)
                hard_metrics[str(ts)] = eval_predictions(p_hd, val_hard_puz, val_hard_sol)

        elapsed = time.time() - t0
        results["models"][mode] = {
            "params": n_params,
            "time_s": round(elapsed, 1),
            "id": id_metrics,
            "hard": hard_metrics,
        }
        id_str = {t: id_metrics[t]["exact_board"] for t in ["2", "4", "8", "16", "32"]}
        hd_str = {t: hard_metrics[t]["exact_board"] for t in ["2", "4", "8", "16", "32"]}
        print(f"  => [{mode:17s}] params={n_params:,} ({elapsed:.1f}s)")
        print(f"     HELD-OUT ORBITS ID   exact-board%: {id_str}")
        print(f"     HELD-OUT ORBITS HARD exact-board%: {hd_str}")

    with open("r3_kuramoto_multiorbit.json", "w") as f:
        json.dump(results, f, indent=2)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=150)
    ts_list = [2, 4, 8, 16, 32]
    styles = {
        "loop_softmax": ("Looped Softmax + ClueField + RelBias", "#6b7280", "--"),
        "loop_signed": ("Looped Signed-Tanh + ClueField + RelBias", "#f59e0b", "-."),
        "kuramoto_no_omega": ("Kuramoto Sphere + Tangent (Omega=0)", "#3b82f6", "-"),
        "kuramoto_full": ("Kuramoto Full (Sphere + Tangent + Omega)", "#10b981", "-"),
    }
    for ax, split, title, lookup in [
        (axes[0], "id", f"Held-Out Orbits: ID (12-16 Clues, 100% Unique)", audit["id"]["train_lookup_baseline_pct"]),
        (axes[1], "hard", f"Held-Out Orbits: Hard OOD (8-10 Clues, 100% Unique)", audit["hard"]["train_lookup_baseline_pct"]),
    ]:
        for m, (lbl, col, ls) in styles.items():
            ys = [results["models"][m][split][str(t)]["exact_board"] for t in ts_list]
            ax.plot(ts_list, ys, marker="o", lw=2.4, ls=ls, color=col, label=lbl)
        ax.axhline(lookup, color="#ef4444", ls=":", lw=1.6, alpha=0.8, label=f"Train-Solution Lookup ({lookup:.1f}%)")
        ax.axvspan(3, 5, color="#ef4444", alpha=0.08, label="Train T ~ U{3,4,5}")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ts_list)
        ax.set_xticklabels([str(t) for t in ts_list])
        ax.set_ylim(-2, 105)
        ax.set_xlabel("Inference Settling Steps T (Zero Retraining)")
        ax.set_ylabel("Exact Unique-Solution Board Recovery (%)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.8)

    fig.suptitle(
        f"Multi-Orbit Kuramoto Mechanism Isolation ({audit['n_train_orbits']} Train / {audit['n_val_orbits']} Held-Out Orbits, 0% Sol Overlap)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig("r3_kuramoto_multiorbit.png", bbox_inches="tight")
    print("DONE R3 KURAMOTO MULTIORBIT")


if __name__ == "__main__":
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'})")
    run()
