"""Unit tests for spherical-reasoner."""

import torch

from spherical_reasoner import VALID_MODES, UnifiedRecurrentSolver


def test_all_modes_forward_backward():
    x = torch.randint(0, 7, (4, 36))
    for mode in VALID_MODES:
        model = UnifiedRecurrentSolver(mode=mode, dim=64, n_heads=4, osc_dim=4)
        for steps in (2, 8):
            out = model(x, n_steps=steps)
            assert out.shape == (4, 36, 6)
            assert torch.isfinite(out).all()
        out.sum().backward()
        for p in model.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()


def test_tangent_projection_orthogonality():
    torch.manual_seed(0)
    x = UnifiedRecurrentSolver._sphere_norm(torch.randn(4, 36, 16, 4))
    v = torch.randn_like(x)
    p = UnifiedRecurrentSolver._project_tangent(x, v)
    assert (x * p).sum(dim=-1).abs().max().item() < 1e-6


def test_validation():
    try:
        UnifiedRecurrentSolver(mode="bad_mode")
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


if __name__ == "__main__":
    test_all_modes_forward_backward()
    test_tangent_projection_orthogonality()
    test_validation()
    print("ALL TESTS PASSED!")
