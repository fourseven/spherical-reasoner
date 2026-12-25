"""Mechanism-isolated recurrent constraint solver architectures.

Holds shared scaffolding strictly identical across all four modes:
  - token + position embeddings, learnable pairwise rel_bias, persistent additive clue_field,
    qkv/out projections, local MLP coupling, learned bounded step size dt, and readout MLP.

Isolates one dynamical ingredient at a time:
  1. 'loop_softmax'      : Positive softmax attention + RMSNorm residual stream
  2. 'loop_signed'       : Signed tanh(scores)/sqrt(T) coupling + RMSNorm residual stream
  3. 'kuramoto_no_omega' : Per-oscillator S^{osc_dim-1} unit spheres + tangent projection + signed coupling (Omega=0)
  4. 'kuramoto_full'     : Per-oscillator spheres + tangent projection + skew natural frequency Omega + signed coupling
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VALID_MODES = ("loop_softmax", "loop_signed", "kuramoto_no_omega", "kuramoto_full")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class UnifiedRecurrentSolver(nn.Module):
    def __init__(
        self,
        mode: str = "kuramoto_no_omega",
        vocab_size: int = 7,
        out_classes: int = 6,
        seq_len: int = 36,
        dim: int = 160,
        n_heads: int = 4,
        osc_dim: int = 4,
    ):
        super().__init__()
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {VALID_MODES}")
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        if dim % osc_dim != 0:
            raise ValueError(f"dim ({dim}) must be divisible by osc_dim ({osc_dim})")

        self.mode = mode
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.osc_dim = osc_dim
        self.n_osc = dim // osc_dim
        self.seq_len = seq_len

        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, dim) * 0.02)
        self.clue_field = nn.Linear(dim, dim)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, seq_len, seq_len))

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.local_coup = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))
        self.log_dt = nn.Parameter(torch.tensor(math.log(0.45)))

        if mode in ("loop_softmax", "loop_signed"):
            self.state_norm = RMSNorm(dim)
        if mode == "kuramoto_full":
            self.omega_raw = nn.Parameter(torch.randn(self.n_osc, osc_dim, osc_dim) * 0.15)

        self.readout = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, out_classes))

    @staticmethod
    def _sphere_norm(x: torch.Tensor) -> torch.Tensor:
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    @staticmethod
    def _project_tangent(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return v - (x * v).sum(dim=-1, keepdim=True) * x

    def forward(self, idx: torch.Tensor, n_steps: int = 4) -> torch.Tensor:
        B, T = idx.shape
        if T != self.seq_len:
            raise ValueError(f"Expected sequence length {self.seq_len}, got {T}")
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
                dx = torch.einsum("kij,btkj->btki", omega, x) + pull if omega is not None else pull
                x = self._sphere_norm(x + dt * dx)
            return self.readout(x.view(B, T, self.dim))

        h = self.state_norm(inp)
        for _ in range(n_steps):
            u = self.state_norm(h)
            q, k, v = self.qkv(u).chunk(3, dim=-1)
            q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale + self.rel_bias.unsqueeze(0)
            J = F.softmax(scores, dim=-1) if self.mode == "loop_softmax" else torch.tanh(scores) / math.sqrt(T)
            coupled = torch.matmul(J, v).transpose(1, 2).contiguous().view(B, T, self.dim)
            field = self.out_proj(coupled) + self.local_coup(u) + c
            h = self.state_norm(h + dt * field)
        return self.readout(h)
